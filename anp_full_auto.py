import argparse
import copy
import inspect
import json
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from anp_main import SMACWrapper, VectorEpsilonQMIXLearner, _collect_safe
from json_collector_poc import JSONCollector
from qmix import BaseMultiAgentEnv, EpisodeReplayBuffer


# ---------------------------------------------------------------------------
# Helpers: AMAD + AR(1) autocorrelation noise scaling & per-agent deficits
# ---------------------------------------------------------------------------

def _amad_ar1_zscore(base_vals: np.ndarray, cur_mean: float, short_w: int) -> Tuple[float, float]:
    """Compute robust drop z-score using AMAD + lag-1 autocorrelation phi."""
    x = np.asarray(base_vals, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0, 0.0

    med = float(np.median(x))
    mad = float(np.median(np.abs(x - med)))
    sigma = 1.4826 * mad
    if sigma < 1e-6:
        sigma = float(np.std(x))
    sigma = max(sigma, 1e-6)

    phi = 0.0
    if x.size >= 3:
        xc = x - float(np.mean(x))
        denom = float(np.dot(xc, xc))
        if denom > 1e-12:
            phi_raw = float(np.dot(xc[:-1], xc[1:]) / denom)
            phi = float(np.clip(phi_raw, 0.0, 0.90))

    vif = (1.0 + phi) / (1.0 - phi)
    se_eff = (sigma / np.sqrt(max(short_w, 1))) * np.sqrt(vif)
    z = (med - float(cur_mean)) / max(se_eff, 1e-6)
    return float(z), float(phi)


def compute_agent_deficits(
    spread_hist: Deque[np.ndarray], n_agents: int, short_w: int, gap_w: int, base_w: int
) -> np.ndarray:
    """Per-agent relative Q-spread drop aligned with the detector window."""
    if len(spread_hist) < short_w + gap_w + base_w:
        return np.zeros(n_agents, dtype=np.float32)

    arr = np.stack(list(spread_hist), axis=0)
    end_b = arr.shape[0] - short_w - gap_w
    start_b = end_b - base_w
    deficits = np.zeros(n_agents, dtype=np.float32)

    for i in range(n_agents):
        b = arr[start_b:end_b, i]
        r = arr[-short_w:, i]
        b, r = b[np.isfinite(b)], r[np.isfinite(r)]
        if b.size == 0 or r.size == 0:
            continue
        b_med = float(np.median(b))
        if b_med > 1e-6:
            deficits[i] = float(np.clip((b_med - float(np.mean(r))) / b_med, 0.0, 1.0))
    return deficits


# ---------------------------------------------------------------------------
# Trigger & Ping-Pong Veto Stack
# ---------------------------------------------------------------------------

@dataclass
class TriggerEvent:
    mode: str                          # "CRASH" | "STAGNANT"
    submode: str                       # "cliff" | "team" | "single"
    episode: int
    target: int
    anchor_ep: Optional[int]
    anchor_rnn: Optional[torch.nn.Module]
    r_drop: float
    s_drop: float
    max_deficit: float
    deficit_margin: float
    z_r: float = 0.0
    z_s: float = 0.0


@dataclass
class PulseHistory:
    pulses_fired: int = 0
    last_pulse_end_ep: Optional[int] = None
    last_target: Optional[int] = None
    agent_last_pulse_end: Dict[int, int] = field(default_factory=dict)


def allow_stagnant_pulse(
    episode: int,
    mode: str,
    target: int,
    max_def: float,
    d_margin: float,
    r_drop: float,
    hist: PulseHistory,
    pulse_max: int = 2,
    global_gap: int = 600,
    self_cooldown: int = 900,
    pingpong_window: int = 1000,
) -> Tuple[bool, str]:
    """Ping-pong veto stack gating pulse launches.

    - V_cap:      max `pulse_max` (2) pulses per run
    - V_gap:      `global_gap` (600) eps global cooldown after any pulse ends
    - V_self:     `self_cooldown` (900) eps per-agent cooldown before re-targeting same agent
    - V_pingpong: for `pingpong_window` (1000) eps after pulsing a different agent, veto
                  STAGNANT on A_j != last_target unless
                  max_def >= 0.25 and d_margin >= 0.10 and r_drop >= 0.03
    - CRASH mode is exempt from V_self and V_pingpong (gated only by V_cap and V_gap).
    """
    if hist.pulses_fired >= pulse_max:
        return False, "V_cap"

    if hist.last_pulse_end_ep is not None and (episode - hist.last_pulse_end_ep) < global_gap:
        return False, "V_gap"

    if mode == "CRASH":
        return True, "OK"

    # STAGNANT-only gates
    prev_self_end = hist.agent_last_pulse_end.get(target)
    if prev_self_end is not None and (episode - prev_self_end) < self_cooldown:
        return False, "V_self"

    if (
        hist.last_target is not None
        and target != hist.last_target
        and hist.last_pulse_end_ep is not None
        and (episode - hist.last_pulse_end_ep) < pingpong_window
    ):
        override = (max_def >= 0.25) and (d_margin >= 0.10) and (r_drop >= 0.03)
        if not override:
            return False, "V_pingpong"

    return True, "OK"


# ---------------------------------------------------------------------------
# Detectors: SimpleSlumpDetector, TwoModeSlumpDetector, MultiFacetVetoDetector
# ---------------------------------------------------------------------------

class SimpleSlumpDetector:
    """Env-agnostic lagged dual-window crash detector (R + Q_spread only)."""

    def __init__(
        self,
        start_ep: int,
        short_w: int = 5,
        base_w: int = 10,
        gap_w: int = 2,
        s_drop_th: float = 0.12,
        r_drop_th: float = 0.07,
        r_cliff_th: float = 0.25,
        confirm_k: int = 2,
        rec_r: float = 0.92,
        rec_k: int = 2,
        cooldown: int = 4,
        stop_delay: int = 350,
    ):
        self.start_ep = start_ep
        self.short_w = short_w
        self.base_w = base_w
        self.gap_w = gap_w
        self.win_len = base_w + gap_w + short_w

        self.s_drop_th = s_drop_th
        self.r_drop_th = r_drop_th
        self.r_cliff_th = r_cliff_th
        self.confirm_k = confirm_k
        self.rec_r = rec_r
        self.rec_k = rec_k
        self.cooldown = cooldown
        self.stop_delay = stop_delay

        self.r_hist: Deque[float] = deque(maxlen=self.win_len)
        self.s_hist: Deque[float] = deque(maxlen=self.win_len)
        self.rnn_hist: Deque[Tuple[int, torch.nn.Module]] = deque(maxlen=self.win_len)

        self.armed = False
        self.c1_base_r = 0.0
        self.c1_r_scale = 1.0
        self.r_cur = 0.0
        self.r_base = 0.0
        self.r_drop = 0.0
        self.s_cur = 0.0
        self.s_base = 0.0
        self.s_drop = 0.0
        self.z_r = 0.0
        self.z_s = 0.0
        self.last_veto = ""

        self.anchor_rnn: Optional[torch.nn.Module] = None
        self.anchor_ep: Optional[int] = None
        self.crash_count = 0
        self.crash_eps: List[int] = []
        self.streak = 0
        self.rec_streak = 0
        self.cd_left = 0
        self.stop_at_ep: Optional[int] = None

    def _compute_window_stats(self) -> Tuple[int, int, np.ndarray, np.ndarray, float]:
        r_arr = np.asarray(self.r_hist, dtype=np.float64)
        s_arr = np.asarray(self.s_hist, dtype=np.float64)
        end_b = self.win_len - self.short_w - self.gap_w
        start_b = end_b - self.base_w

        r_cur = float(np.mean(r_arr[-self.short_w:]))
        s_cur = float(np.mean(s_arr[-self.short_w:]))
        r_base = float(np.median(r_arr[start_b:end_b]))
        s_base = float(np.median(s_arr[start_b:end_b]))
        r_scale = max(abs(r_base), float(np.std(r_arr[start_b:end_b])), 1e-3)

        self.r_cur, self.r_base = r_cur, r_base
        self.s_cur, self.s_base = s_cur, s_base
        self.r_drop = (r_base - r_cur) / r_scale
        self.s_drop = (s_base - s_cur) / max(abs(s_base), 1e-6)
        self.z_r, _ = _amad_ar1_zscore(r_arr[start_b:end_b], r_cur, self.short_w)
        self.z_s, _ = _amad_ar1_zscore(s_arr[start_b:end_b], s_cur, self.short_w)
        return start_b, end_b, r_arr, s_arr, r_scale

    def _snapshot_midpoint(self, start_b: int, end_b: int) -> Tuple[Optional[int], Optional[torch.nn.Module]]:
        anc_idx = (start_b + end_b) // 2
        if len(self.rnn_hist) > anc_idx:
            ep, rnn = self.rnn_hist[anc_idx]
            return ep, copy.deepcopy(rnn)
        return None, None

    def update(
        self,
        episode: int,
        eval_r: float,
        eval_s: float,
        eval_rnn: Optional[torch.nn.Module],
        device,
        deficits: Optional[np.ndarray] = None,
        suppress_trigger: bool = False,
        spread_hist: Optional[Deque[np.ndarray]] = None,
    ) -> Tuple[Optional[TriggerEvent], bool]:
        """Returns (TriggerEvent_or_None, should_stop_now)."""
        if episode < self.start_ep:
            return None, False

        self.r_hist.append(float(eval_r))
        self.s_hist.append(float(eval_s))
        if eval_rnn is not None:
            snap = copy.deepcopy(eval_rnn).to(device)
            snap.eval()
            for p in snap.parameters():
                p.requires_grad_(False)
            self.rnn_hist.append((episode, snap))

        if self.stop_at_ep is not None:
            return None, (episode >= self.stop_at_ep)

        if len(self.r_hist) < self.win_len:
            return None, False

        start_b, end_b, _, _, r_scale = self._compute_window_stats()

        if self.cd_left > 0:
            self.cd_left -= 1
            return None, False

        if not self.armed:
            if self.crash_count == 0 and self.s_base > 1e-6:
                self.armed = True
                self.streak = 0
                # Fall through into evaluation on the first full window
            elif self.crash_count >= 1:
                r_thresh = self.c1_base_r - (1.0 - self.rec_r) * self.c1_r_scale
                self.rec_streak = (self.rec_streak + 1) if (self.r_cur >= r_thresh) else 0
                if self.rec_streak >= self.rec_k:
                    self.armed = True
                    self.streak = 0
                    self.rec_streak = 0
            if not self.armed:
                return None, False

        if suppress_trigger:
            self.streak = 0
            return None, False

        is_cliff = self.r_drop >= self.r_cliff_th
        is_team = (self.s_drop >= self.s_drop_th) and (self.r_drop >= self.r_drop_th)
        hit = is_cliff or is_team
        self.streak = (self.streak + 1) if hit else 0

        if self.streak >= self.confirm_k:
            self.crash_count += 1
            self.crash_eps.append(episode)
            self.armed = False
            self.streak = 0
            self.rec_streak = 0
            self.cd_left = self.cooldown

            anc_ep, anc_rnn = self._snapshot_midpoint(start_b, end_b)
            self.anchor_ep, self.anchor_rnn = anc_ep, anc_rnn
            if self.crash_count == 1:
                self.c1_base_r = self.r_base
                self.c1_r_scale = r_scale

            top_a = int(np.argmax(deficits)) if deficits is not None and len(deficits) > 0 else 0
            sorted_d = np.sort(deficits) if deficits is not None and len(deficits) > 0 else np.zeros(1)
            d_margin = float(sorted_d[-1] - sorted_d[-2]) if len(sorted_d) > 1 else float(sorted_d[-1])
            submode = "cliff" if is_cliff else "team"

            evt = TriggerEvent(
                mode="CRASH",
                submode=submode,
                episode=episode,
                target=top_a,
                anchor_ep=anc_ep,
                anchor_rnn=anc_rnn,
                r_drop=self.r_drop,
                s_drop=self.s_drop,
                max_deficit=float(deficits[top_a]) if deficits is not None and len(deficits) > 0 else 0.0,
                deficit_margin=d_margin,
                z_r=self.z_r,
                z_s=self.z_s,
            )
            return evt, False

        return None, False


class TwoModeSlumpDetector(SimpleSlumpDetector):
    """2-Mode detector: CRASH (team/cliff) + STAGNANT (single-agent 1/n-dilution fix)."""

    def __init__(
        self,
        start_ep: int,
        stag_def_th: float = 0.20,
        stag_margin_th: float = 0.07,
        stag_confirm_k: int = 2,
        **kwargs,
    ):
        super().__init__(start_ep=start_ep, **kwargs)
        self.stag_def_th = stag_def_th
        self.stag_margin_th = stag_margin_th
        self.stag_confirm_k = stag_confirm_k
        self.stag_streak = 0
        self.stag_agent: Optional[int] = None

    def update(
        self,
        episode: int,
        eval_r: float,
        eval_s: float,
        eval_rnn: Optional[torch.nn.Module],
        device,
        deficits: Optional[np.ndarray] = None,
        suppress_trigger: bool = False,
        spread_hist: Optional[Deque[np.ndarray]] = None,
    ) -> Tuple[Optional[TriggerEvent], bool]:
        if episode < self.start_ep:
            return None, False

        self.r_hist.append(float(eval_r))
        self.s_hist.append(float(eval_s))
        if eval_rnn is not None:
            snap = copy.deepcopy(eval_rnn).to(device)
            snap.eval()
            for p in snap.parameters():
                p.requires_grad_(False)
            self.rnn_hist.append((episode, snap))

        if self.stop_at_ep is not None:
            return None, (episode >= self.stop_at_ep)

        if len(self.r_hist) < self.win_len:
            return None, False

        start_b, end_b, _, _, r_scale = self._compute_window_stats()

        if self.cd_left > 0:
            self.cd_left -= 1
            return None, False

        if not self.armed:
            if self.s_base > 1e-6:
                self.armed = True
                self.streak = 0
                self.stag_streak = 0
                self.stag_agent = None
            if not self.armed:
                return None, False

        if suppress_trigger:
            self.streak = 0
            self.stag_streak = 0
            self.stag_agent = None
            return None, False

        defs = deficits if deficits is not None and len(deficits) > 0 else np.zeros(1, dtype=np.float32)
        top_a = int(np.argmax(defs))
        sorted_d = np.sort(defs)
        max_def = float(defs[top_a])
        d_margin = float(sorted_d[-1] - sorted_d[-2]) if len(sorted_d) > 1 else max_def

        # Mode 1: CRASH (team-wide / cliff)
        is_cliff = self.r_drop >= self.r_cliff_th
        is_team = (self.r_drop >= self.r_drop_th) and (self.s_drop >= self.s_drop_th)
        self.streak = (self.streak + 1) if (is_cliff or is_team) else 0

        # Mode 2: STAGNANT (single-agent 1/n-dilution fix)
        stag_hit = (
            (self.r_drop >= 0.0)
            and (max_def >= self.stag_def_th)
            and (d_margin >= self.stag_margin_th)
        )
        if stag_hit:
            if self.stag_agent == top_a:
                self.stag_streak += 1
            else:
                self.stag_agent = top_a
                self.stag_streak = 1
        else:
            self.stag_agent = None
            self.stag_streak = 0

        fired_mode: Optional[str] = None
        fired_submode = ""
        if self.streak >= self.confirm_k:
            fired_mode = "CRASH"
            fired_submode = "cliff" if is_cliff else "team"
        elif self.stag_streak >= self.stag_confirm_k:
            fired_mode = "STAGNANT"
            fired_submode = "single"

        if fired_mode is not None:
            self.crash_count += 1
            self.crash_eps.append(episode)
            self.streak = 0
            self.stag_streak = 0
            self.stag_agent = None
            self.cd_left = self.cooldown

            anc_ep, anc_rnn = self._snapshot_midpoint(start_b, end_b)
            self.anchor_ep, self.anchor_rnn = anc_ep, anc_rnn
            if self.crash_count == 1:
                self.c1_base_r = self.r_base
                self.c1_r_scale = r_scale

            return TriggerEvent(
                mode=fired_mode,
                submode=fired_submode,
                episode=episode,
                target=top_a,
                anchor_ep=anc_ep,
                anchor_rnn=anc_rnn,
                r_drop=self.r_drop,
                s_drop=self.s_drop,
                max_deficit=max_def,
                deficit_margin=d_margin,
                z_r=self.z_r,
                z_s=self.z_s,
            ), False

        return None, False


class MultiFacetVetoDetector(SimpleSlumpDetector):
    """Two-Stage Pin -> 5-Facet Veto -> Confirm detector.

    Stage 1 (Pin): Locks baseline-midpoint RNN snapshot, frozen baseline arrays,
    and candidate target/mode.
    Stage 2 (Confirm): Checks next `confirm_wait=2` checkpoints (50 eps) against
    the frozen pin baseline. V_R/V_mag/V_id/V_noise reset immediately; V_snap
    defers once on a single-checkpoint bounce and resets on the 2nd hit.
    """

    def __init__(
        self,
        start_ep: int,
        confirm_wait: int = 2,
        pin_single_r_drop_th: float = 0.02,
        single_r_drop_th: float = 0.025,
        pin_single_def_th: float = 0.20,
        pin_single_margin_th: float = 0.08,
        team_mag_veto_th: float = 0.10,
        max_snap_strikes: int = 2,
        **kwargs,
    ):
        super().__init__(start_ep=start_ep, **kwargs)
        self.confirm_wait = confirm_wait
        self.pin_single_r_drop_th = pin_single_r_drop_th
        self.single_r_drop_th = single_r_drop_th
        self.pin_single_def_th = pin_single_def_th
        self.pin_single_margin_th = pin_single_margin_th
        self.team_mag_veto_th = team_mag_veto_th
        self.max_snap_strikes = max_snap_strikes

        self.pinned = False
        self.cand_anchor_rnn: Optional[torch.nn.Module] = None
        self.cand_anchor_ep: Optional[int] = None
        self.cand_target: Optional[int] = None
        self.cand_mode: Optional[str] = None      # "CRASH" | "STAGNANT"
        self.cand_submode: Optional[str] = None   # "cliff" | "team" | "single"
        self.cand_base_r: float = 0.0
        self.cand_base_s: float = 0.0
        self.cand_base_agent_s: float = 0.0
        self.cand_r_scale: float = 1.0
        self.cand_base_r_arr: Optional[np.ndarray] = None
        self.cand_base_s_arr: Optional[np.ndarray] = None
        self.cand_base_spread_arr: Optional[np.ndarray] = None
        self.pin_checks_done: int = 0
        self.snap_strikes: int = 0
        self.veto_log: List[Dict[str, Any]] = []

    def _agent_window_stats(
        self, spread_hist: Optional[Deque[np.ndarray]], target: int
    ) -> Tuple[float, float, float]:
        """Return (base_med, inst_s, agent_z_s) for `target` from per-agent spread history."""
        if spread_hist is None or len(spread_hist) < self.win_len:
            return 0.0, 0.0, self.z_s

        arr = np.stack(list(spread_hist), axis=0)
        if target < 0 or target >= arr.shape[1]:
            return 0.0, 0.0, self.z_s

        end_b = arr.shape[0] - self.short_w - self.gap_w
        start_b = end_b - self.base_w
        b = arr[start_b:end_b, target]
        r = arr[-self.short_w:, target]
        b, r = b[np.isfinite(b)], r[np.isfinite(r)]
        if b.size == 0 or r.size == 0:
            return 0.0, 0.0, self.z_s

        b_med = float(np.median(b))
        r_mean = float(np.mean(r))
        inst_s = float(arr[-1, target]) if np.isfinite(arr[-1, target]) else r_mean
        agent_z_s, _ = _amad_ar1_zscore(b, r_mean, self.short_w)
        return b_med, inst_s, agent_z_s

    def _frozen_stage2_stats(
        self,
        deficits: np.ndarray,
        top_a: int,
        d_margin: float,
        target: int,
        spread_hist: Optional[Deque[np.ndarray]],
    ) -> Dict[str, Any]:
        """Score current short window against the baseline frozen at Stage 1 pin."""
        f_r_drop = (self.cand_base_r - self.r_cur) / max(self.cand_r_scale, 1e-3)
        f_s_drop = (self.cand_base_s - self.s_cur) / max(abs(self.cand_base_s), 1e-6)
        f_z_r = (
            _amad_ar1_zscore(self.cand_base_r_arr, self.r_cur, self.short_w)[0]
            if self.cand_base_r_arr is not None
            else self.z_r
        )
        f_z_s = (
            _amad_ar1_zscore(self.cand_base_s_arr, self.s_cur, self.short_w)[0]
            if self.cand_base_s_arr is not None
            else self.z_s
        )

        f_defs = deficits
        f_top_a = top_a
        f_d_margin = d_margin
        inst_agent_s = 0.0
        f_agent_z_s = f_z_s

        if (
            self.cand_base_spread_arr is not None
            and spread_hist is not None
            and len(spread_hist) >= self.short_w
        ):
            cur_sp = np.stack(list(spread_hist)[-self.short_w:], axis=0)
            n_agents = self.cand_base_spread_arr.shape[1]
            f_defs = np.zeros(n_agents, dtype=np.float32)
            for i in range(n_agents):
                b = self.cand_base_spread_arr[:, i]
                r = cur_sp[:, i]
                b, r = b[np.isfinite(b)], r[np.isfinite(r)]
                if b.size == 0 or r.size == 0:
                    continue
                b_med = float(np.median(b))
                if b_med > 1e-6:
                    f_defs[i] = float(np.clip((b_med - float(np.mean(r))) / b_med, 0.0, 1.0))

            f_top_a = int(np.argmax(f_defs))
            sorted_d = np.sort(f_defs)
            f_d_margin = float(sorted_d[-1] - sorted_d[-2]) if len(sorted_d) > 1 else float(f_defs[f_top_a])

            if 0 <= target < n_agents:
                b_t = self.cand_base_spread_arr[:, target]
                r_t = cur_sp[:, target]
                b_t, r_t = b_t[np.isfinite(b_t)], r_t[np.isfinite(r_t)]
                if b_t.size > 0 and r_t.size > 0:
                    r_t_mean = float(np.mean(r_t))
                    inst_agent_s = float(cur_sp[-1, target]) if np.isfinite(cur_sp[-1, target]) else r_t_mean
                    f_agent_z_s, _ = _amad_ar1_zscore(b_t, r_t_mean, self.short_w)
        elif self.cand_submode == "single":
            _, inst_agent_s, f_agent_z_s = self._agent_window_stats(spread_hist, target)

        t_def = float(f_defs[target]) if 0 <= target < len(f_defs) else 0.0
        return {
            "r_drop": f_r_drop,
            "s_drop": f_s_drop,
            "z_r": f_z_r,
            "z_s": f_z_s,
            "agent_z_s": f_agent_z_s,
            "inst_agent_s": inst_agent_s,
            "t_def": t_def,
            "top_a": f_top_a,
            "d_margin": f_d_margin,
        }

    def _reset_pin(self, episode: Optional[int] = None, reason: str = "") -> None:
        if reason and episode is not None:
            self.last_veto = reason
            self.veto_log.append(
                {
                    "ep_1idx": episode + 1,
                    "cand_mode": self.cand_mode,
                    "cand_submode": self.cand_submode,
                    "cand_target": self.cand_target,
                    "reason": reason,
                }
            )
            print(
                f"    [MFVETO RESET] Ep {episode + 1}: veto={reason} "
                f"(pinned {self.cand_submode} A{self.cand_target})"
            )
        self.pinned = False
        self.cand_anchor_rnn = None
        self.cand_anchor_ep = None
        self.cand_target = None
        self.cand_mode = None
        self.cand_submode = None
        self.cand_base_r = 0.0
        self.cand_base_s = 0.0
        self.cand_base_agent_s = 0.0
        self.cand_r_scale = 1.0
        self.cand_base_r_arr = None
        self.cand_base_s_arr = None
        self.cand_base_spread_arr = None
        self.pin_checks_done = 0
        self.snap_strikes = 0

    def _check_five_facets(
        self,
        eval_r: float,
        eval_s: float,
        st: Dict[str, Any],
    ) -> Tuple[str, str]:
        """Returns ('PASS'|'HOLD'|'RESET', reason)."""
        sub = self.cand_submode
        target = int(self.cand_target) if self.cand_target is not None else st["top_a"]
        r_drop, s_drop = st["r_drop"], st["s_drop"]
        z_r, z_s, agent_z_s = st["z_r"], st["z_s"], st["agent_z_s"]

        # 1. V_R: frozen rolling r_drop floor (split by submode)
        if sub == "cliff":
            if r_drop < 0.20:
                return "RESET", f"V_R(r_drop={r_drop:.3f}<0.20)"
        elif sub == "team":
            if r_drop < 0.06:
                return "RESET", f"V_R(r_drop={r_drop:.3f}<0.06)"
        else:
            if r_drop < self.single_r_drop_th:
                return "RESET", f"V_R(r_drop={r_drop:.3f}<{self.single_r_drop_th:.3f})"

        # 2. V_mag: frozen magnitude check (with hysteresis for team)
        if sub == "team":
            if s_drop < self.team_mag_veto_th:
                return "RESET", f"V_mag(s_drop={s_drop:.3f}<{self.team_mag_veto_th:.2f})"
        elif sub == "single":
            if st["t_def"] < 0.18 or st["d_margin"] < 0.07:
                return "RESET", f"V_mag(def={st['t_def']:.3f}<0.18 or dM={st['d_margin']:.3f}<0.07)"

        # 3. V_id (single only): target identity stability
        if sub == "single" and st["top_a"] != target:
            return "RESET", f"V_id(top=A{st['top_a']}!=A{target})"

        # 4. V_noise (AMAD + lag-1 autocorrelation phi against frozen baseline)
        if sub == "cliff":
            if z_r < 3.5:
                return "RESET", f"V_noise(z_r={z_r:.2f}<3.5)"
        elif sub == "team":
            if z_r < 1.8 or z_s < 1.5:
                return "RESET", f"V_noise(z_r={z_r:.2f}<1.8 or z_s={z_s:.2f}<1.5)"
        else:
            if z_r < 1.8 or agent_z_s < 1.5:
                return "RESET", f"V_noise(z_r={z_r:.2f}<1.8 or agent_z_s={agent_z_s:.2f}<1.5)"

        # 5. V_snap (team / single only): 2-strike instantaneous drop vs pinned baseline
        if sub in ("team", "single"):
            inst_r_drop = (self.cand_base_r - eval_r) / max(self.cand_r_scale, 1e-3)
            if sub == "single" and self.cand_base_agent_s > 1e-6:
                inst_s_drop = (self.cand_base_agent_s - st["inst_agent_s"]) / self.cand_base_agent_s
                s_label = "inst_agent_s"
            else:
                inst_s_drop = (self.cand_base_s - eval_s) / max(abs(self.cand_base_s), 1e-6)
                s_label = "inst_s"

            if inst_r_drop < 0.02 and inst_s_drop < 0.05:
                self.snap_strikes += 1
                detail = f"inst_r={inst_r_drop:.3f}<0.02 & {s_label}={inst_s_drop:.3f}<0.05"
                if self.snap_strikes >= self.max_snap_strikes:
                    return "RESET", f"V_snap({detail}, strikes={self.snap_strikes})"
                return "HOLD", f"V_snap_hold({detail}, strike={self.snap_strikes}/{self.max_snap_strikes})"

        return "PASS", ""

    def update(
        self,
        episode: int,
        eval_r: float,
        eval_s: float,
        eval_rnn: Optional[torch.nn.Module],
        device,
        deficits: Optional[np.ndarray] = None,
        suppress_trigger: bool = False,
        spread_hist: Optional[Deque[np.ndarray]] = None,
    ) -> Tuple[Optional[TriggerEvent], bool]:
        self.last_veto = ""
        if episode < self.start_ep:
            return None, False

        self.r_hist.append(float(eval_r))
        self.s_hist.append(float(eval_s))
        if eval_rnn is not None:
            snap = copy.deepcopy(eval_rnn).to(device)
            snap.eval()
            for p in snap.parameters():
                p.requires_grad_(False)
            self.rnn_hist.append((episode, snap))

        if self.stop_at_ep is not None:
            return None, (episode >= self.stop_at_ep)

        if len(self.r_hist) < self.win_len:
            return None, False

        start_b, end_b, r_arr, s_arr, r_scale = self._compute_window_stats()

        if self.cd_left > 0:
            self.cd_left -= 1
            return None, False

        # Arm on first full window and fall through directly into evaluation
        if not self.armed:
            if self.s_base > 1e-6:
                self.armed = True
            if not self.armed:
                return None, False

        if suppress_trigger:
            if self.pinned:
                self._reset_pin()
            return None, False

        defs = deficits if deficits is not None and len(deficits) > 0 else np.zeros(1, dtype=np.float32)
        top_a = int(np.argmax(defs))
        sorted_d = np.sort(defs)
        max_def = float(defs[top_a])
        d_margin = float(sorted_d[-1] - sorted_d[-2]) if len(sorted_d) > 1 else max_def

        # Stage 2: Verify pinned candidate across next `confirm_wait` checkpoints
        if self.pinned:
            target = int(self.cand_target) if self.cand_target is not None else top_a
            st = self._frozen_stage2_stats(defs, top_a, d_margin, target, spread_hist)
            status, reason = self._check_five_facets(eval_r, eval_s, st)

            if status == "RESET":
                self._reset_pin(episode=episode, reason=reason)
                return None, False
            if status == "HOLD":
                self.last_veto = reason
                print(
                    f"    [MFVETO HOLD] Ep {episode + 1}: {reason} "
                    f"(pinned {self.cand_submode} A{self.cand_target}, "
                    f"checks={self.pin_checks_done}/{self.confirm_wait})"
                )
                return None, False

            self.pin_checks_done += 1
            if self.pin_checks_done >= self.confirm_wait:
                self.crash_count += 1
                self.crash_eps.append(episode)
                self.cd_left = self.cooldown
                self.anchor_ep = self.cand_anchor_ep
                self.anchor_rnn = self.cand_anchor_rnn

                evt = TriggerEvent(
                    mode=str(self.cand_mode),
                    submode=str(self.cand_submode),
                    episode=episode,
                    target=target,
                    anchor_ep=self.cand_anchor_ep,
                    anchor_rnn=self.cand_anchor_rnn,
                    r_drop=st["r_drop"],
                    s_drop=st["s_drop"],
                    max_deficit=st["t_def"],
                    deficit_margin=st["d_margin"],
                    z_r=st["z_r"],
                    z_s=st["agent_z_s"] if self.cand_submode == "single" else st["z_s"],
                )
                self._reset_pin()
                return evt, False

            return None, False

        # Stage 1: Pin candidate without firing
        cand_mode: Optional[str] = None
        cand_submode: Optional[str] = None
        if self.r_drop >= self.r_cliff_th:
            cand_mode, cand_submode = "CRASH", "cliff"
        elif self.r_drop >= self.r_drop_th and self.s_drop >= self.s_drop_th:
            cand_mode, cand_submode = "CRASH", "team"
        elif (
            self.r_drop >= self.pin_single_r_drop_th
            and max_def >= self.pin_single_def_th
            and d_margin >= self.pin_single_margin_th
        ):
            cand_mode, cand_submode = "STAGNANT", "single"

        if cand_mode is not None:
            anc_ep, anc_rnn = self._snapshot_midpoint(start_b, end_b)
            base_spread_arr = None
            agent_base_s = 0.0
            if spread_hist is not None and len(spread_hist) >= self.win_len:
                sp_arr = np.stack(list(spread_hist), axis=0)
                sp_end_b = sp_arr.shape[0] - self.short_w - self.gap_w
                sp_start_b = sp_end_b - self.base_w
                base_spread_arr = sp_arr[sp_start_b:sp_end_b].copy()
                if cand_submode == "single" and 0 <= top_a < base_spread_arr.shape[1]:
                    b_t = base_spread_arr[:, top_a]
                    b_t = b_t[np.isfinite(b_t)]
                    agent_base_s = float(np.median(b_t)) if b_t.size > 0 else 0.0

            self.pinned = True
            self.cand_anchor_ep = anc_ep
            self.cand_anchor_rnn = anc_rnn
            self.cand_target = top_a
            self.cand_mode = cand_mode
            self.cand_submode = cand_submode
            self.cand_base_r = self.r_base
            self.cand_base_s = self.s_base
            self.cand_base_agent_s = agent_base_s
            self.cand_r_scale = r_scale
            self.cand_base_r_arr = r_arr[start_b:end_b].copy()
            self.cand_base_s_arr = s_arr[start_b:end_b].copy()
            self.cand_base_spread_arr = base_spread_arr
            self.pin_checks_done = 0
            self.snap_strikes = 0
            print(
                f"    [MFVETO PIN] Ep {episode + 1}: {cand_mode}/{cand_submode} "
                f"target=A{top_a} | anchor={(anc_ep + 1) if anc_ep is not None else -1} | "
                f"r_drop={self.r_drop * 100:.1f}% s_drop={self.s_drop * 100:.1f}% "
                f"def={max_def:.3f} dM={d_margin:.3f}"
            )

        return None, False


# ---------------------------------------------------------------------------
# Targeted AnP Pulse State, Recent-Mix Replay, and Non-Target Q-Anchoring
# ---------------------------------------------------------------------------

class TargetedAnPPulse:
    """Manages a 200-ep targeted AnP pulse + 100-ep post-pulse recent-mix tail."""

    def __init__(
        self,
        pulse_len: int = 200,
        eps_start: float = 0.40,
        eps_end: float = 0.05,
        lam_anc_init: float = 0.10,
        anneal_tail_frac: float = 0.25,
        post_mix_eps: int = 100,
    ):
        self.pulse_len = pulse_len
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.lam_anc_init = lam_anc_init
        self.anneal_tail_frac = anneal_tail_frac
        self.post_mix_eps = post_mix_eps

        self.active: bool = False
        self.pulse_id: int = 0
        self.mode: str = ""
        self.submode: str = ""
        self.target: Optional[int] = None
        self.anchor_rnn: Optional[torch.nn.Module] = None
        self.anchor_ep: Optional[int] = None
        self.start_ep: int = -1
        self.end_ep: int = -1
        self.history = PulseHistory()

    def start(self, episode: int, evt: TriggerEvent) -> None:
        self.pulse_id += 1
        self.active = True
        self.mode = evt.mode
        self.submode = evt.submode
        self.target = evt.target
        self.anchor_rnn = evt.anchor_rnn
        if self.anchor_rnn is not None:
            self.anchor_rnn.eval()
            for p in self.anchor_rnn.parameters():
                p.requires_grad_(False)
        self.anchor_ep = evt.anchor_ep
        self.start_ep = episode + 1
        self.end_ep = self.start_ep + self.pulse_len

        self.history.pulses_fired += 1
        self.history.last_target = evt.target
        print(
            f"\n>>> [ANP PULSE #{self.pulse_id} START] Ep {self.start_ep + 1}..{self.end_ep} | "
            f"mode={evt.mode}/{evt.submode} | target=A{evt.target} | "
            f"anchor={(evt.anchor_ep + 1) if evt.anchor_ep is not None else -1} | "
            f"eps={self.eps_start:.2f}->{self.eps_end:.2f} | lam_anc={self.lam_anc_init:.3f}"
        )

    def maybe_finish(self, episode: int) -> bool:
        if self.active and episode >= self.end_ep:
            self.active = False
            self.history.last_pulse_end_ep = self.end_ep
            if self.target is not None:
                self.history.agent_last_pulse_end[self.target] = self.end_ep
            print(
                f"\n>>> [ANP PULSE #{self.pulse_id} END] Ep {episode + 1} | "
                f"target=A{self.target} | recent-mix tail until Ep {self.end_ep + self.post_mix_eps}"
            )
            return True
        return False

    def use_recent_mix(self, episode: int) -> bool:
        if self.active:
            return True
        if self.end_ep > 0 and episode < (self.end_ep + self.post_mix_eps):
            return True
        return False

    def get_eps_vec(self, episode: int, n_agents: int, base_eps: float) -> np.ndarray:
        if not self.active or self.target is None:
            return np.full(n_agents, base_eps, dtype=np.float32)

        progress = float(np.clip((episode - self.start_ep) / max(self.pulse_len - 1, 1), 0.0, 1.0))
        target_eps = self.eps_start - (self.eps_start - self.eps_end) * progress
        eps_vec = np.full(n_agents, self.eps_end, dtype=np.float32)
        eps_vec[self.target] = float(target_eps)
        return eps_vec

    def get_lam_anc(self, episode: int) -> float:
        if not self.active or self.anchor_rnn is None or self.lam_anc_init <= 0.0:
            return 0.0

        ep_in_pulse = max(0, episode - self.start_ep)
        anneal_start = int(round(self.pulse_len * (1.0 - self.anneal_tail_frac)))
        if ep_in_pulse < anneal_start:
            return float(self.lam_anc_init)
        tail_len = max(self.pulse_len - anneal_start, 1)
        tail_frac = float(np.clip((ep_in_pulse - anneal_start) / tail_len, 0.0, 1.0))
        return float(self.lam_anc_init * (1.0 - tail_frac))


def sample_recent_mix_batch(
    buffer: EpisodeReplayBuffer,
    recent_episodes: Deque[Dict[str, np.ndarray]],
    batch_size: int = 32,
    recent_frac: float = 0.5,
) -> Dict[str, Any]:
    """Recent-mix replay batch matching `buffer.sample(...)` format."""
    n_recent = int(round(batch_size * recent_frac))
    if len(recent_episodes) < n_recent or n_recent <= 0:
        return buffer.sample(batch_size)

    n_old = batch_size - n_recent
    rec_eps = random.sample(list(recent_episodes), n_recent)
    if n_old <= 0:
        ref = buffer.sample(1)
        out: Dict[str, Any] = {}
        for k, ref_val in ref.items():
            rec_np = np.stack([ep[k] for ep in rec_eps], axis=0)
            out[k] = (
                torch.as_tensor(rec_np, dtype=ref_val.dtype, device=ref_val.device)
                if torch.is_tensor(ref_val)
                else rec_np.astype(ref_val.dtype, copy=False)
            )
        return out

    old_batch = buffer.sample(n_old)
    mixed: Dict[str, Any] = {}
    for k, old_val in old_batch.items():
        rec_np = np.stack([ep[k] for ep in rec_eps], axis=0)
        if torch.is_tensor(old_val):
            rec_t = torch.as_tensor(rec_np, dtype=old_val.dtype, device=old_val.device)
            mixed[k] = torch.cat([old_val, rec_t], dim=0)
        else:
            mixed[k] = np.concatenate([old_val, rec_np.astype(old_val.dtype, copy=False)], axis=0)
    return mixed


def train_step_with_q_anchoring(
    learner: VectorEpsilonQMIXLearner,
    batch: Dict[str, Any],
    n_agents: int,
    anchor_rnn: Optional[torch.nn.Module],
    target_agent: Optional[int],
    lam_anc: float,
    train_sig_params: set,
) -> float:
    """Runs QMIX TD update + non-target (j != i*) Q-anchoring loss."""
    # Native path if VectorEpsilonQMIXLearner.train_step already supports anchor args
    if anchor_rnn is not None and lam_anc > 0.0 and "anchor_rnn" in train_sig_params:
        kwargs: Dict[str, Any] = {"anchor_rnn": anchor_rnn}
        if "lam_anc" in train_sig_params:
            kwargs["lam_anc"] = lam_anc
        elif "anchor_lambda" in train_sig_params:
            kwargs["anchor_lambda"] = lam_anc
        if "target_agent" in train_sig_params:
            kwargs["target_agent"] = target_agent
        elif "perturb_agent" in train_sig_params:
            kwargs["perturb_agent"] = target_agent
        elif "anchor_target" in train_sig_params:
            kwargs["anchor_target"] = target_agent
        learner.train_step(batch, **kwargs)
        return 0.0

    # Standard TD step
    learner.train_step(batch)

    if anchor_rnn is None or target_agent is None or lam_anc <= 0.0:
        return 0.0
    if not hasattr(learner, "_build_inputs"):
        return 0.0

    optimizer = getattr(learner, "optimizer", None) or getattr(learner, "rnn_optimizer", None)
    if optimizer is None:
        return 0.0

    device = learner.device
    obs = batch["obs"]
    filled = batch["filled"]
    avail = batch.get("avail_actions")
    obs_t = obs.to(device) if torch.is_tensor(obs) else torch.as_tensor(obs, dtype=torch.float32, device=device)
    filled_t = (
        filled.to(device) if torch.is_tensor(filled) else torch.as_tensor(filled, dtype=torch.float32, device=device)
    )
    avail_t = (
        (avail.to(device) if torch.is_tensor(avail) else torch.as_tensor(avail, dtype=torch.float32, device=device))
        if avail is not None
        else None
    )

    bsz, seq_len_plus1 = obs_t.shape[0], obs_t.shape[1]
    seq_len = seq_len_plus1 - 1

    # Non-target mask: 1 for j != i*, 0 for j == i*
    agent_mask = torch.ones((1, n_agents, 1), dtype=torch.float32, device=device)
    agent_mask[0, target_agent, 0] = 0.0

    h_cur = learner.eval_rnn.init_hidden(bsz * n_agents).to(device)
    h_anc = anchor_rnn.init_hidden(bsz * n_agents).to(device)

    total_loss = torch.tensor(0.0, device=device)
    total_weight = torch.tensor(0.0, device=device)

    for t in range(seq_len):
        step_mask = filled_t[:, t].view(bsz, 1, 1)
        if float(step_mask.sum().item()) == 0.0:
            continue
        inp = learner._build_inputs(obs_t[:, t], bsz).view(bsz * n_agents, -1)
        q_cur, h_cur = learner.eval_rnn(inp, h_cur)
        with torch.no_grad():
            q_anc, h_anc = anchor_rnn(inp, h_anc)

        q_cur = q_cur.view(bsz, n_agents, -1)
        q_anc = q_anc.view(bsz, n_agents, -1)

        mask = step_mask * agent_mask
        if avail_t is not None:
            mask = mask * avail_t[:, t]
        sq_err = F.mse_loss(q_cur, q_anc, reduction="none") * mask
        total_loss = total_loss + sq_err.sum()
        total_weight = total_weight + (
            mask.sum() if avail_t is not None else mask.sum() * q_cur.shape[-1]
        )

    if float(total_weight.item()) <= 0.0:
        return 0.0

    anc_loss = lam_anc * (total_loss / total_weight)
    optimizer.zero_grad()
    anc_loss.backward()
    torch.nn.utils.clip_grad_norm_(learner.eval_rnn.parameters(), 10.0)
    optimizer.step()
    return float(anc_loss.item())


# ---------------------------------------------------------------------------
# Evaluation & Pre-Crash Dossier
# ---------------------------------------------------------------------------

def _anchor_greedy_actions(
    anchor_rnn: torch.nn.Module,
    learner: VectorEpsilonQMIXLearner,
    obs,
    avail: List[List[int]],
    anc_hidden: torch.Tensor,
    n_agents: int,
) -> Tuple[List[int], torch.Tensor]:
    obs_t = torch.FloatTensor(np.array(obs)).unsqueeze(0).to(learner.device)
    inputs = learner._build_inputs(obs_t, 1).view(n_agents, -1)
    with torch.no_grad():
        anc_q, next_hidden = anchor_rnn(inputs, anc_hidden)
        anc_q = anc_q.cpu().numpy()
    actions = [
        int(np.argmax(np.where(np.asarray(avail[i]) == 1, anc_q[i], -1e9)))
        for i in range(n_agents)
    ]
    return actions, next_hidden


def evaluate_greedy_agnostic(
    env: BaseMultiAgentEnv,
    learner: VectorEpsilonQMIXLearner,
    env_info: Dict[str, Any],
    num_episodes: int = 20,
    anchor_rnn: Optional[torch.nn.Module] = None,
    anchor_target: Optional[int] = None,
    compute_flips: bool = True,
) -> Dict[str, Any]:
    """Greedy eval using only R, legal-action Q-values, and actions."""
    n_agents = env_info["n_agents"]
    n_actions = env_info["n_actions"]
    use_flips = compute_flips and (anchor_rnn is not None) and hasattr(learner, "_build_inputs")

    eval_rewards, eval_lens = [], []
    agent_q_maxs: List[List[float]] = [[] for _ in range(n_agents)]
    agent_q_spreads: List[List[float]] = [[] for _ in range(n_agents)]
    agent_counts = np.zeros((n_agents, n_actions), dtype=np.int64)
    anc_flips, anc_steps = 0, 0
    pert_flips, pert_steps = 0, 0

    for _ in range(num_episodes):
        obs, _ = env.reset()
        hidden = learner.eval_rnn.init_hidden(n_agents).to(learner.device)
        anc_hidden = anchor_rnn.init_hidden(n_agents).to(learner.device) if use_flips else None
        ep_reward, steps = 0.0, 0

        for _ in range(env_info["episode_limit"]):
            avail = [env.get_avail_agent_actions(i) for i in range(n_agents)]
            actions, hidden, q_vals = learner.select_action(obs, hidden, avail, epsilon=0.0)

            anc_actions = None
            if use_flips:
                anc_actions, anc_hidden = _anchor_greedy_actions(
                    anchor_rnn, learner, obs, avail, anc_hidden, n_agents
                )

            for i in range(n_agents):
                mask = np.asarray(avail[i]) == 1
                if int(np.sum(mask)) <= 1:
                    continue
                lq = np.asarray(q_vals[i])[mask]
                q_max = float(np.max(lq))
                agent_q_maxs[i].append(q_max)
                agent_q_spreads[i].append(float(q_max - np.mean(lq)))
                agent_counts[i, actions[i]] += 1

                if anc_actions is not None:
                    flipped = int(actions[i] != anc_actions[i])
                    if i == anchor_target:
                        pert_flips += flipped
                        pert_steps += 1
                    else:
                        anc_flips += flipped
                        anc_steps += 1

            reward, terminated, _, next_obs, _ = env.step(actions)
            ep_reward += reward
            obs = next_obs
            steps += 1
            if terminated:
                break

        eval_rewards.append(ep_reward)
        eval_lens.append(steps)

    per_q_max = np.array([np.mean(x) if x else np.nan for x in agent_q_maxs], dtype=np.float32)
    per_q_spread = np.array([np.mean(x) if x else np.nan for x in agent_q_spreads], dtype=np.float32)
    per_h = np.full(n_agents, np.nan, dtype=np.float32)
    for i in range(n_agents):
        tot = int(np.sum(agent_counts[i]))
        if tot > 0:
            p = agent_counts[i] / float(tot)
            p = p[p > 0]
            per_h[i] = float(-np.sum(p * np.log(p)))

    valid_max = per_q_max[np.isfinite(per_q_max)]
    valid_spr = per_q_spread[np.isfinite(per_q_spread)]
    q_mean = float(np.mean(valid_max)) if valid_max.size > 0 else 0.0
    q_spread = float(np.mean(valid_spr)) if valid_spr.size > 0 else 0.0

    return {
        "eval_score": float(np.mean(eval_rewards)),
        "eval_score_std": float(np.std(eval_rewards)),
        "ep_len": float(np.mean(eval_lens)),
        "q_mean": q_mean,
        "q_spread": q_spread,
        "per_agent_q_max": per_q_max,
        "per_agent_q_spread": per_q_spread,
        "per_agent_h": per_h,
        "flip_anc": (anc_flips / anc_steps) if anc_steps > 0 else 0.0,
        "flip_pert": (pert_flips / pert_steps) if pert_steps > 0 else 0.0,
    }


def build_precrash_dossier(
    history: List[Dict[str, Any]],
    crash_num: int,
    trigger_ep: int,
    anchor_ep: Optional[int],
    mode: str = "CRASH",
    submode: str = "team",
    target: int = -1,
    lead_ckpts: int = 12,
) -> Dict[str, Any]:
    """Holistic pre-trigger summary over the `lead_ckpts` (300 ep) lead-in."""
    window = history[-lead_ckpts:]
    if not window:
        return {}

    trig = window[-1]
    base_slice = window[: max(1, len(window) // 3)]

    def _mean(rows, key):
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else 0.0

    base_r = _mean(base_slice, "eval_score")
    base_s = _mean(base_slice, "eval_q_spread")
    base_qm = _mean(base_slice, "eval_q_mean")
    base_len = _mean(base_slice, "eval_ep_len")
    r_scale = max(abs(base_r), 1e-3)

    def _first_lead(pred) -> Optional[int]:
        for row in window:
            if pred(row):
                return int(trigger_ep - row["ep_1idx"])
        return None

    precursors = {
        "q_spread_drop_10pct_lead_eps": _first_lead(
            lambda r: base_s > 1e-6 and (base_s - r["eval_q_spread"]) / base_s >= 0.10
        ),
        "q_mean_drop_10pct_lead_eps": _first_lead(
            lambda r: abs(base_qm) > 1e-3 and (base_qm - r["eval_q_mean"]) / abs(base_qm) >= 0.10
        ),
        "eval_r_drop_10pct_lead_eps": _first_lead(
            lambda r: (base_r - r["eval_score"]) / r_scale >= 0.10
        ),
        "ep_len_drop_10pct_lead_eps": _first_lead(
            lambda r: base_len > 1e-3 and (base_len - r["eval_ep_len"]) / base_len >= 0.10
        ),
        "agent_deficit_15pct_lead_eps": _first_lead(
            lambda r: r.get("max_deficit", 0.0) >= 0.15
        ),
    }

    deficits = trig.get("agent_deficits", [])
    n_degraded = sum(1 for d in deficits if d >= 0.12)
    collapse_pattern = (
        "single_agent" if n_degraded == 1 else ("team_wide" if n_degraded >= 2 else "return_only")
    )

    return {
        "crash_num": crash_num,
        "mode": mode,
        "submode": submode,
        "trigger_ep": trigger_ep,
        "anchor_ep": anchor_ep if anchor_ep is not None else -1,
        "top_lazy_agent": target if target >= 0 else trig.get("lazy_agent", -1),
        "max_deficit": round(float(trig.get("max_deficit", 0.0)), 4),
        "deficit_margin": round(float(trig.get("deficit_margin", 0.0)), 4),
        "collapse_pattern": collapse_pattern,
        "agent_deficits_at_trigger": deficits,
        "baseline_vs_trigger": {
            "eval_score": [round(base_r, 3), round(float(trig["eval_score"]), 3)],
            "eval_score_std": [
                round(_mean(base_slice, "eval_score_std"), 3),
                round(float(trig["eval_score_std"]), 3),
            ],
            "eval_ep_len": [round(base_len, 2), round(float(trig["eval_ep_len"]), 2)],
            "eval_q_mean": [round(base_qm, 4), round(float(trig["eval_q_mean"]), 4)],
            "eval_q_spread": [round(base_s, 4), round(float(trig["eval_q_spread"]), 4)],
            "r_drop_pct": round(float(trig["r_drop"]) * 100.0, 2),
            "s_drop_pct": round(float(trig["s_drop"]) * 100.0, 2),
        },
        "precursor_lead_times_eps": precursors,
        "lead_in_trace": [
            {
                "ep": r["ep_1idx"],
                "R": round(r["eval_score"], 2),
                "R_std": round(r["eval_score_std"], 2),
                "len": round(r["eval_ep_len"], 1),
                "Q_m": round(r["eval_q_mean"], 4),
                "Q_s": round(r["eval_q_spread"], 4),
                "r_drop": round(r["r_drop"], 3),
                "s_drop": round(r["s_drop"], 3),
                "deficits": r["agent_deficits"],
                "entropies": r["agent_entropies"],
            }
            for r in window
        ],
    }


# ---------------------------------------------------------------------------
# Main AnP Detection + Pulse Pipeline
# ---------------------------------------------------------------------------

def _make_detector(detector_type: str, det_start: int, stop_delay: int) -> SimpleSlumpDetector:
    if detector_type == "mfveto":
        return MultiFacetVetoDetector(start_ep=det_start, stop_delay=stop_delay)
    if detector_type == "twomode":
        return TwoModeSlumpDetector(start_ep=det_start, stop_delay=stop_delay)
    if detector_type == "simple":
        return SimpleSlumpDetector(start_ep=det_start, stop_delay=stop_delay)
    raise ValueError(f"Unknown detector_type: {detector_type}")


def run_crash_grabber(
    env: BaseMultiAgentEnv,
    seed: int,
    explore_stop: int,
    run_label: str = "2s3z",
    total_episodes: int = 4500,
    start_ep: Optional[int] = None,
    stop_delay: int = 350,
    compute_flips: bool = True,
    save_anchor_ckpt: bool = True,
    detector_type: str = "mfveto",
    enable_pulse: bool = True,
    pulse_len: int = 200,
    pulse_max: int = 2,
    lam_anc_init: float = 0.10,
    recent_k: int = 200,
    recent_frac: float = 0.5,
    batch_size: int = 32,
) -> Dict[str, Any]:
    det_start = explore_stop if start_ep is None else start_ep
    env_info = env.get_env_info()
    n_agents = env_info["n_agents"]

    mode_tag = f"anp_{detector_type}" if enable_pulse else f"vanilla_{detector_type}"
    tag = f"qmix_{mode_tag}_seed{seed}_exp{explore_stop}_{run_label}"
    collector = JSONCollector(tag)
    collect_sig = inspect.signature(collector.collect)
    collect_accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in collect_sig.parameters.values()
    )
    collect_allowed_params = set(collect_sig.parameters.keys())

    detector = _make_detector(detector_type, det_start=det_start, stop_delay=stop_delay)
    spread_hist: Deque[np.ndarray] = deque(maxlen=detector.win_len)
    pulse = TargetedAnPPulse(pulse_len=pulse_len, lam_anc_init=lam_anc_init)

    learner = VectorEpsilonQMIXLearner(env_info=env_info, lr=0.001, target_update_interval=200)
    train_sig_params = set(inspect.signature(learner.train_step).parameters.keys())

    buffer = EpisodeReplayBuffer(
        capacity=2500,
        episode_limit=env_info["episode_limit"],
        n_agents=n_agents,
        obs_dim=env_info["obs_dim"],
        state_dim=env_info["state_dim"],
        n_actions=env_info["n_actions"],
    )
    recent_episodes: Deque[Dict[str, np.ndarray]] = deque(maxlen=recent_k)

    print("\n" + "=" * 78)
    print(
        f"ANP PIPELINE | Map={run_label} | Det={detector_type} | Pulse={enable_pulse} | "
        f"Seed={seed} | exp_stop={explore_stop} | det_start={det_start} | Horizon={total_episodes}"
    )
    print("=" * 78)

    episode_rewards: List[float] = []
    eval_history: List[Dict[str, Any]] = []
    dossiers: List[Dict[str, Any]] = []
    pulse_events: List[Dict[str, Any]] = []
    gate_vetoes: List[Dict[str, Any]] = []
    anchor_ckpt_paths: List[str] = []
    stopped_ep = total_episodes

    for episode in range(total_episodes):
        pulse.maybe_finish(episode)

        if explore_stop > 0 and episode < explore_stop:
            base_eps = max(0.05, 1.0 - (0.95 * (episode / explore_stop)))
        else:
            base_eps = 0.05

        eps_vec = pulse.get_eps_vec(episode, n_agents=n_agents, base_eps=base_eps)
        lam_anc = pulse.get_lam_anc(episode)

        ep_data = {
            "obs": np.zeros((env_info["episode_limit"] + 1, n_agents, env_info["obs_dim"]), dtype=np.float32),
            "actions": np.zeros((env_info["episode_limit"], n_agents), dtype=np.int64),
            "rewards": np.zeros((env_info["episode_limit"], 1), dtype=np.float32),
            "states": np.zeros((env_info["episode_limit"] + 1, env_info["state_dim"]), dtype=np.float32),
            "avail_actions": np.zeros((env_info["episode_limit"] + 1, n_agents, env_info["n_actions"]), dtype=np.float32),
            "terminated": np.zeros((env_info["episode_limit"], 1), dtype=np.float32),
            "filled": np.zeros((env_info["episode_limit"], 1), dtype=np.float32),
        }

        obs, state = env.reset()
        hidden = learner.eval_rnn.init_hidden(n_agents).to(learner.device)
        total_reward, step = 0.0, 0

        while step < env_info["episode_limit"]:
            avail = [env.get_avail_agent_actions(i) for i in range(n_agents)]
            ep_data["obs"][step] = np.array(obs)
            ep_data["states"][step] = np.array(state)
            ep_data["avail_actions"][step] = np.array(avail)

            actions, hidden, _ = learner.select_action(obs, hidden, avail, epsilon=eps_vec)
            reward, terminated, info, next_obs, next_state = env.step(actions)
            truncated = (step + 1 >= env_info["episode_limit"]) or info.get("episode_limit", False)

            ep_data["actions"][step] = actions
            ep_data["rewards"][step] = reward
            ep_data["terminated"][step] = float(terminated and not truncated)
            ep_data["filled"][step] = 1.0

            total_reward += reward
            obs, state = next_obs, next_state
            step += 1
            if terminated:
                break

        ep_data["obs"][step] = np.array(obs)
        ep_data["states"][step] = np.array(state)
        ep_data["avail_actions"][step] = np.array(
            [env.get_avail_agent_actions(i) for i in range(n_agents)]
        )

        buffer.insert(ep_data)
        recent_episodes.append(ep_data)
        episode_rewards.append(total_reward)

        if buffer.size >= batch_size:
            if pulse.use_recent_mix(episode):
                batch = sample_recent_mix_batch(
                    buffer, recent_episodes, batch_size=batch_size, recent_frac=recent_frac
                )
            else:
                batch = buffer.sample(batch_size)

            train_step_with_q_anchoring(
                learner=learner,
                batch=batch,
                n_agents=n_agents,
                anchor_rnn=pulse.anchor_rnn if pulse.active else None,
                target_agent=pulse.target if pulse.active else None,
                lam_anc=lam_anc,
                train_sig_params=train_sig_params,
            )

        if (episode + 1) % 25 == 0:
            active_anchor = pulse.anchor_rnn if pulse.anchor_rnn is not None else detector.anchor_rnn
            active_target = pulse.target

            eval_stats = evaluate_greedy_agnostic(
                env,
                learner,
                env_info,
                num_episodes=20,
                anchor_rnn=active_anchor,
                anchor_target=active_target,
                compute_flips=compute_flips,
            )
            eval_r = eval_stats["eval_score"]
            eval_s = eval_stats["q_spread"]

            if episode >= det_start:
                spread_hist.append(eval_stats["per_agent_q_spread"].copy())
                deficits = compute_agent_deficits(
                    spread_hist, n_agents, detector.short_w, detector.gap_w, detector.base_w
                )
            else:
                deficits = np.zeros(n_agents, dtype=np.float32)

            evt, early_stop = detector.update(
                episode=episode,
                eval_r=eval_r,
                eval_s=eval_s,
                eval_rnn=learner.eval_rnn,
                device=learner.device,
                deficits=deficits,
                suppress_trigger=pulse.active,
                spread_hist=spread_hist,
            )

            top_a = int(np.argmax(deficits))
            sorted_d = np.sort(deficits)
            d_margin = float(sorted_d[-1] - sorted_d[-2]) if len(sorted_d) > 1 else float(deficits[top_a])

            pulse_launched = False
            gate_reason = ""
            if evt is not None:
                print(
                    f"\n>>> [TRIGGER #{detector.crash_count} | {evt.mode}/{evt.submode}] Ep {episode + 1}: "
                    f"target=A{evt.target} | anchor={(evt.anchor_ep + 1) if evt.anchor_ep is not None else -1} | "
                    f"R={detector.r_cur:.2f}(-{evt.r_drop * 100:.1f}%) | "
                    f"S={detector.s_cur:.4f}(-{evt.s_drop * 100:.1f}%) | "
                    f"def={evt.max_deficit:.3f} dM={evt.deficit_margin:.3f} | "
                    f"zR={evt.z_r:.2f} zS={evt.z_s:.2f}"
                )

                if save_anchor_ckpt and evt.anchor_rnn is not None and evt.anchor_ep is not None:
                    ckpt_path = (
                        f"anchor_{run_label}_{detector_type}_seed{seed}_exp{explore_stop}"
                        f"_p{detector.crash_count}_ep{evt.anchor_ep + 1}.pt"
                    )
                    torch.save(evt.anchor_rnn.state_dict(), ckpt_path)
                    anchor_ckpt_paths.append(ckpt_path)

                if enable_pulse:
                    allowed, gate_reason = allow_stagnant_pulse(
                        episode=episode,
                        mode=evt.mode,
                        target=evt.target,
                        max_def=evt.max_deficit,
                        d_margin=evt.deficit_margin,
                        r_drop=evt.r_drop,
                        hist=pulse.history,
                        pulse_max=pulse_max,
                    )
                    if allowed:
                        pulse.start(episode, evt)
                        pulse_launched = True
                        pulse_events.append(
                            {
                                "pulse_id": pulse.pulse_id,
                                "trigger_ep": episode + 1,
                                "start_ep": pulse.start_ep + 1,
                                "end_ep": pulse.end_ep,
                                "mode": evt.mode,
                                "submode": evt.submode,
                                "target": evt.target,
                                "anchor_ep": (evt.anchor_ep + 1) if evt.anchor_ep is not None else -1,
                            }
                        )
                    else:
                        gate_vetoes.append(
                            {
                                "ep_1idx": episode + 1,
                                "mode": evt.mode,
                                "submode": evt.submode,
                                "target": evt.target,
                                "reason": gate_reason,
                            }
                        )
                        print(
                            f"    [PULSE GATE VETO] Ep {episode + 1}: {gate_reason} "
                            f"({evt.mode}/{evt.submode} A{evt.target})"
                        )

            if pulse.active:
                status_tag = f"PULSE{pulse.pulse_id}:A{pulse.target}"
            elif isinstance(detector, MultiFacetVetoDetector) and detector.pinned:
                status_tag = f"PIN:{detector.cand_submode}"
            elif detector.crash_count > 0:
                status_tag = f"TRIG{detector.crash_count}"
            else:
                status_tag = "NOMINAL"

            avg_train_25 = float(np.mean(episode_rewards[-25:]))
            avg_train_100 = float(np.mean(episode_rewards[-100:]))

            payload: Dict[str, Any] = {
                "episode": episode,
                "total_episodes": total_episodes,
                "seed": seed,
                "explore_stop": explore_stop,
                "status": status_tag,
                "status_tag": status_tag,
                "epsilon": float(base_eps),
                "target_epsilon": float(eps_vec[pulse.target]) if pulse.active and pulse.target is not None else float(base_eps),
                "lam_anc": float(lam_anc),
                "pulse_active": pulse.active,
                "pulse_id": pulse.pulse_id,
                "pulse_target": pulse.target if pulse.target is not None else -1,
                "recent_mix_active": pulse.use_recent_mix(episode),
                "avg_train": avg_train_25,
                "train_std": float(np.std(episode_rewards[-25:])),
                "r_slope": avg_train_25 - avg_train_100,
                "eval_score": eval_r,
                "eval_score_std": eval_stats["eval_score_std"],
                "eval_ep_len": eval_stats["ep_len"],
                "eval_q_mean": eval_stats["q_mean"],
                "eval_q_spread": eval_s,
                "r_cur_roll": detector.r_cur,
                "r_base_med": detector.r_base,
                "r_drop": detector.r_drop,
                "s_cur_roll": detector.s_cur,
                "s_base_med": detector.s_base,
                "s_drop": detector.s_drop,
                "z_r": detector.z_r,
                "z_s": detector.z_s,
                "max_deficit": float(deficits[top_a]),
                "lazy_agent": top_a,
                "deficit_margin": d_margin,
                "agent_q_max": [round(float(x), 4) if np.isfinite(x) else None for x in eval_stats["per_agent_q_max"]],
                "agent_spreads": [round(float(x), 4) if np.isfinite(x) else None for x in eval_stats["per_agent_q_spread"]],
                "agent_entropies": [round(float(x), 4) if np.isfinite(x) else None for x in eval_stats["per_agent_h"]],
                "agent_deficits": [round(float(x), 4) for x in deficits],
                "flip_anc": eval_stats["flip_anc"],
                "flip_pert": eval_stats["flip_pert"],
                "crash_count": detector.crash_count,
                "crash_armed": detector.armed,
                "anchor_ep": (pulse.anchor_ep if pulse.anchor_ep is not None else (detector.anchor_ep if detector.anchor_ep is not None else -1)),
                "gate_reason": gate_reason,
                "veto_reason": detector.last_veto,
                "pulse_launched": pulse_launched,
                "stop_at_ep": detector.stop_at_ep if detector.stop_at_ep is not None else -1,
            }
            _collect_safe(collector, collect_accepts_kwargs, collect_allowed_params, payload)

            hist_row = dict(payload)
            hist_row["ep_1idx"] = episode + 1
            eval_history.append(hist_row)

            if evt is not None:
                dossiers.append(
                    build_precrash_dossier(
                        eval_history,
                        crash_num=detector.crash_count,
                        trigger_ep=episode + 1,
                        anchor_ep=(evt.anchor_ep + 1) if evt.anchor_ep is not None else None,
                        mode=evt.mode,
                        submode=evt.submode,
                        target=evt.target,
                    )
                )

            print(
                f"Ep {episode + 1:04d}/{total_episodes} [{status_tag:10s}] | "
                f"R:{eval_r:5.2f}({detector.r_drop * 100:+5.1f}%) | "
                f"S:{eval_s:.3f}({detector.s_drop * 100:+5.1f}%) | "
                f"A{top_a}[def:{deficits[top_a]:.3f} dM:{d_margin:.3f}] | "
                f"Flip[anc:{eval_stats['flip_anc'] * 100:4.1f}% pert:{eval_stats['flip_pert'] * 100:4.1f}%] | "
                f"lam:{lam_anc:.3f}"
            )

            if early_stop:
                stopped_ep = episode + 1
                break

    env.close()
    collector.close()

    trigger_eps = [e + 1 for e in detector.crash_eps]
    latest_dossier = dossiers[-1] if dossiers else {}

    return {
        "map_name": run_label,
        "detector_type": detector_type,
        "enable_pulse": enable_pulse,
        "seed": seed,
        "explore_stop": explore_stop,
        "det_start_ep": det_start,
        "stopped_ep": stopped_ep,
        # Legacy keys expected by anp_launcher.py
        "crash_eps": trigger_eps,
        "anchor_ep": latest_dossier.get("anchor_ep", -1),
        "anchor_target": latest_dossier.get("top_lazy_agent", -1),
        "anchor_ckpt": anchor_ckpt_paths[-1] if anchor_ckpt_paths else None,
        # New AnP pipeline keys
        "trigger_eps": trigger_eps,
        "pulses": pulse_events,
        "gate_vetoes": gate_vetoes,
        "mfveto_resets": detector.veto_log if isinstance(detector, MultiFacetVetoDetector) else [],
        "anchor_ckpts": anchor_ckpt_paths,
        "precrash_dossiers": dossiers,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AnP QMIX/SMAC detector and pulse pipeline")
    parser.add_argument("--map", dest="map_name", type=str, default="2s3z")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--explore-stop", type=int, default=1360)
    parser.add_argument("--start-ep", type=int, default=None, help="Defaults to --explore-stop")
    parser.add_argument("--total-episodes", type=int, default=4500)
    parser.add_argument("--stop-delay", type=int, default=350)
    parser.add_argument("--detector", type=str, choices=["mfveto", "twomode", "simple"], default="mfveto")
    parser.add_argument("--detect-only", action="store_true", help="Disable AnP pulses (detection only)")
    parser.add_argument("--pulse-len", type=int, default=200)
    parser.add_argument("--pulse-max", type=int, default=2)
    parser.add_argument("--lam-anc", type=float, default=0.10)
    parser.add_argument("--recent-k", type=int, default=200)
    parser.add_argument("--recent-frac", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--no-flips", action="store_true")
    parser.add_argument("--no-save-anchor", action="store_true")
    parser.add_argument("--summary-out", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed = random.SystemRandom().randint(0, 99) if args.seed is None else args.seed

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    env = SMACWrapper(map_name=args.map_name, seed=seed)
    result = run_crash_grabber(
        env=env,
        seed=seed,
        explore_stop=args.explore_stop,
        run_label=args.map_name,
        total_episodes=args.total_episodes,
        start_ep=args.start_ep,
        stop_delay=args.stop_delay,
        compute_flips=not args.no_flips,
        save_anchor_ckpt=not args.no_save_anchor,
        detector_type=args.detector,
        enable_pulse=not args.detect_only,
        pulse_len=args.pulse_len,
        pulse_max=args.pulse_max,
        lam_anc_init=args.lam_anc,
        recent_k=args.recent_k,
        recent_frac=args.recent_frac,
        batch_size=args.batch_size,
    )

    if args.summary_out:
        with open(args.summary_out, "w") as f:
            json.dump(result, f, indent=2)
        print(f">>> [RUN SUMMARY SAVED] {args.summary_out}")


if __name__ == "__main__":
    main()