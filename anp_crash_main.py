import argparse
import copy
import inspect
import json
import random
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch

from anp_main import SMACWrapper, VectorEpsilonQMIXLearner, _collect_safe
from json_collector_poc import JSONCollector
from qmix import BaseMultiAgentEnv, EpisodeReplayBuffer


class SimpleSlumpDetector:
    """Env-agnostic lagged dual-window crash detector (R + Q_spread only).

    Compares the recent `short_w` mean of (R, Q_spread) against a lagged
    `base_w` median `gap_w` checkpoints earlier. Works with any `explore_stop`
    and any return sign/scale.
    """

    def __init__(
        self,
        start_ep: int,
        short_w: int = 5,          # 125 eps recent window (at 25-ep evals)
        base_w: int = 10,          # 250 eps lagged baseline window
        gap_w: int = 2,            # 50 eps guard band
        s_drop_th: float = 0.12,   # 12% Q-spread drop (paired with R drop)
        r_drop_th: float = 0.07,   # 7% R drop (paired with Q-spread drop)
        r_cliff_th: float = 0.20,  # 20% pure R cliff
        confirm_k: int = 2,        # consecutive eval checkpoints to confirm
        rec_r: float = 0.92,       # R recovery fraction to re-arm after Crash #1
        rec_k: int = 2,            # consecutive eval checkpoints to re-arm
        cooldown: int = 4,         # 100 eps cooldown after Crash #1
        stop_delay: int = 350,     # tail episodes after Crash #2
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

        self.anchor_rnn: Optional[torch.nn.Module] = None
        self.anchor_ep: Optional[int] = None
        self.crash_count = 0
        self.crash_eps: List[int] = []
        self.streak = 0
        self.rec_streak = 0
        self.cd_left = 0
        self.stop_at_ep: Optional[int] = None

    def update(
        self,
        episode: int,
        eval_r: float,
        eval_s: float,
        eval_rnn: Optional[torch.nn.Module],
        device,
    ) -> Tuple[int, bool]:
        """Returns (triggered_crash_num_or_0, should_stop_now)."""
        if episode < self.start_ep:
            return 0, False

        self.r_hist.append(float(eval_r))
        self.s_hist.append(float(eval_s))
        if eval_rnn is not None and self.crash_count == 0:
            snap = copy.deepcopy(eval_rnn).to(device)
            snap.eval()
            self.rnn_hist.append((episode, snap))

        if self.stop_at_ep is not None:
            return 0, (episode >= self.stop_at_ep)

        if len(self.r_hist) < self.win_len:
            return 0, False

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

        if self.cd_left > 0:
            self.cd_left -= 1
            return 0, False

        if not self.armed:
            if self.crash_count == 0 and s_base > 1e-6:
                self.armed = True
                self.streak = 0
            elif self.crash_count == 1:
                r_thresh = self.c1_base_r - (1.0 - self.rec_r) * self.c1_r_scale
                self.rec_streak = (self.rec_streak + 1) if (r_cur >= r_thresh) else 0
                if self.rec_streak >= self.rec_k:
                    self.armed = True
                    self.streak = 0
                    self.rec_streak = 0
            return 0, False

        hit = ((self.s_drop >= self.s_drop_th) and (self.r_drop >= self.r_drop_th)) or (
            self.r_drop >= self.r_cliff_th
        )
        self.streak = (self.streak + 1) if hit else 0

        if self.streak >= self.confirm_k:
            self.crash_count += 1
            self.crash_eps.append(episode)
            self.armed = False
            self.streak = 0
            self.rec_streak = 0
            self.cd_left = self.cooldown

            print(
                f"\n>>> [CRASH #{self.crash_count}] Ep {episode + 1}: "
                f"R={r_cur:.2f} (base {r_base:.2f}, -{self.r_drop * 100:.1f}%) | "
                f"S={s_cur:.4f} (base {s_base:.4f}, -{self.s_drop * 100:.1f}%)"
            )

            if self.crash_count == 1:
                self.c1_base_r = r_base
                self.c1_r_scale = r_scale
                anc_idx = (start_b + end_b) // 2
                if len(self.rnn_hist) > anc_idx:
                    self.anchor_ep, self.anchor_rnn = self.rnn_hist[anc_idx]
                    print(f">>> [ANCHOR FROZEN] Baseline midpoint Ep {self.anchor_ep + 1}")
                self.rnn_hist.clear()
            else:
                self.stop_at_ep = episode + self.stop_delay
                print(f">>> [STOP SCHEDULED] Ep {self.stop_at_ep + 1} (+{self.stop_delay} ep)")

            return self.crash_count, False

        return 0, False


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
    lead_ckpts: int = 12,
) -> Dict[str, Any]:
    """Holistic pre-crash summary over the `lead_ckpts` (300 ep) lead-in."""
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
        "trigger_ep": trigger_ep,
        "anchor_ep": anchor_ep if anchor_ep is not None else -1,
        "top_lazy_agent": trig.get("lazy_agent", -1),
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
) -> Dict[str, Any]:
    det_start = explore_stop if start_ep is None else start_ep
    env_info = env.get_env_info()
    tag = f"qmix_crash_seed{seed}_exp{explore_stop}_{run_label}"
    collector = JSONCollector(tag)
    collect_sig = inspect.signature(collector.collect)
    collect_accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in collect_sig.parameters.values()
    )
    collect_allowed_params = set(collect_sig.parameters.keys())

    detector = SimpleSlumpDetector(start_ep=det_start, stop_delay=stop_delay)
    spread_hist: Deque[np.ndarray] = deque(maxlen=detector.win_len)

    learner = VectorEpsilonQMIXLearner(env_info=env_info, lr=0.001, target_update_interval=200)
    buffer = EpisodeReplayBuffer(
        capacity=2500,
        episode_limit=env_info["episode_limit"],
        n_agents=env_info["n_agents"],
        obs_dim=env_info["obs_dim"],
        state_dim=env_info["state_dim"],
        n_actions=env_info["n_actions"],
    )

    print("\n" + "=" * 74)
    print(
        f"CRASH GRABBER | Label={run_label} | Seed={seed} | "
        f"explore_stop={explore_stop} | det_start={det_start} | Horizon={total_episodes}"
    )
    print("=" * 74)

    episode_rewards: List[float] = []
    eval_history: List[Dict[str, Any]] = []
    dossiers: List[Dict[str, Any]] = []
    anchor_target: Optional[int] = None
    anchor_ckpt_path: Optional[str] = None
    stopped_ep = total_episodes

    for episode in range(total_episodes):
        if explore_stop > 0 and episode < explore_stop:
            eps = max(0.05, 1.0 - (0.95 * (episode / explore_stop)))
        else:
            eps = 0.05
        eps_vec = np.full(env_info["n_agents"], eps, dtype=np.float32)

        ep_data = {
            "obs": np.zeros((env_info["episode_limit"] + 1, env_info["n_agents"], env_info["obs_dim"]), dtype=np.float32),
            "actions": np.zeros((env_info["episode_limit"], env_info["n_agents"]), dtype=np.int64),
            "rewards": np.zeros((env_info["episode_limit"], 1), dtype=np.float32),
            "states": np.zeros((env_info["episode_limit"] + 1, env_info["state_dim"]), dtype=np.float32),
            "avail_actions": np.zeros((env_info["episode_limit"] + 1, env_info["n_agents"], env_info["n_actions"]), dtype=np.float32),
            "terminated": np.zeros((env_info["episode_limit"], 1), dtype=np.float32),
            "filled": np.zeros((env_info["episode_limit"], 1), dtype=np.float32),
        }

        obs, state = env.reset()
        hidden = learner.eval_rnn.init_hidden(env_info["n_agents"]).to(learner.device)
        total_reward, step = 0.0, 0

        while step < env_info["episode_limit"]:
            avail = [env.get_avail_agent_actions(i) for i in range(env_info["n_agents"])]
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
            [env.get_avail_agent_actions(i) for i in range(env_info["n_agents"])]
        )

        buffer.insert(ep_data)
        episode_rewards.append(total_reward)

        if buffer.size >= 32:
            learner.train_step(buffer.sample(32))

        if (episode + 1) % 25 == 0:
            eval_stats = evaluate_greedy_agnostic(
                env,
                learner,
                env_info,
                num_episodes=20,
                anchor_rnn=detector.anchor_rnn,
                anchor_target=anchor_target,
                compute_flips=compute_flips,
            )
            eval_r = eval_stats["eval_score"]
            eval_s = eval_stats["q_spread"]

            if episode >= det_start:
                spread_hist.append(eval_stats["per_agent_q_spread"].copy())
                deficits = compute_agent_deficits(
                    spread_hist, env_info["n_agents"], detector.short_w, detector.gap_w, detector.base_w
                )
            else:
                deficits = np.zeros(env_info["n_agents"], dtype=np.float32)

            crash_triggered, early_stop = detector.update(
                episode, eval_r, eval_s, learner.eval_rnn, learner.device
            )

            top_a = int(np.argmax(deficits))
            sorted_d = np.sort(deficits)
            d_margin = float(sorted_d[-1] - sorted_d[-2]) if len(sorted_d) > 1 else float(deficits[top_a])
            status_tag = f"CRASH{detector.crash_count}" if detector.crash_count > 0 else "NOMINAL"

            if crash_triggered == 1 and detector.anchor_rnn is not None:
                anchor_target = top_a
                if save_anchor_ckpt and anchor_ckpt_path is None:
                    anchor_ckpt_path = (
                        f"anchor_{run_label}_seed{seed}_exp{explore_stop}_ep{detector.anchor_ep + 1}.pt"
                    )
                    torch.save(detector.anchor_rnn.state_dict(), anchor_ckpt_path)
                    print(f">>> [SAVED ANCHOR] {anchor_ckpt_path} | target=A{anchor_target}")

            avg_train_25 = float(np.mean(episode_rewards[-25:]))
            avg_train_100 = float(np.mean(episode_rewards[-100:]))

            # Keep 0-indexed `episode` for JSONCollector compatibility with anp_auto_poc.py
            payload: Dict[str, Any] = {
                "episode": episode,
                "total_episodes": total_episodes,
                "seed": seed,
                "explore_stop": explore_stop,
                "status": status_tag,
                "status_tag": status_tag,
                "epsilon": float(eps),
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
                "anchor_ep": detector.anchor_ep if detector.anchor_ep is not None else -1,
                "stop_at_ep": detector.stop_at_ep if detector.stop_at_ep is not None else -1,
            }
            _collect_safe(collector, collect_accepts_kwargs, collect_allowed_params, payload)

            hist_row = dict(payload)
            hist_row["ep_1idx"] = episode + 1
            eval_history.append(hist_row)

            if crash_triggered > 0:
                dossiers.append(
                    build_precrash_dossier(
                        eval_history,
                        crash_num=crash_triggered,
                        trigger_ep=episode + 1,
                        anchor_ep=(detector.anchor_ep + 1) if detector.anchor_ep is not None else None,
                    )
                )

            print(
                f"Ep {episode + 1:04d}/{total_episodes} [{status_tag}] | "
                f"R:{eval_r:5.2f}({detector.r_drop * 100:+5.1f}%) | "
                f"S:{eval_s:.3f}({detector.s_drop * 100:+5.1f}%) | "
                f"A{top_a}[def:{deficits[top_a]:.3f} dD:{d_margin:.3f}] | "
                f"Flip[anc:{eval_stats['flip_anc'] * 100:4.1f}% pert:{eval_stats['flip_pert'] * 100:4.1f}%] | "
                f"Eps:{eps:.3f}"
            )

            if early_stop:
                stopped_ep = episode + 1
                print(
                    f"\n>>> [EARLY STOP] Seed={seed} | explore_stop={explore_stop} | "
                    f"Anchor={detector.anchor_ep + 1} | Crashes={[e + 1 for e in detector.crash_eps]} | "
                    f"Stopped={stopped_ep}"
                )
                break

    env.close()
    collector.close()

    return {
        "map_name": run_label,
        "seed": seed,
        "explore_stop": explore_stop,
        "det_start_ep": det_start,
        "stopped_ep": stopped_ep,
        "crash_eps": [e + 1 for e in detector.crash_eps],
        "anchor_ep": (detector.anchor_ep + 1) if detector.anchor_ep is not None else -1,
        "anchor_target": anchor_target if anchor_target is not None else -1,
        "anchor_ckpt": anchor_ckpt_path,
        "precrash_dossiers": dossiers,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Env-agnostic QMIX crash grabber")
    parser.add_argument("--map", dest="map_name", type=str, default="2s3z")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--explore-stop", type=int, default=1360)
    parser.add_argument("--start-ep", type=int, default=None, help="Defaults to --explore-stop")
    parser.add_argument("--total-episodes", type=int, default=4500)
    parser.add_argument("--stop-delay", type=int, default=350)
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
    )

    if args.summary_out:
        with open(args.summary_out, "w") as f:
            json.dump(result, f, indent=2)
        print(f">>> [RUN SUMMARY SAVED] {args.summary_out}")


if __name__ == "__main__":
    main()