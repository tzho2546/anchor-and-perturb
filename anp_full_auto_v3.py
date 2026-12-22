import copy
import inspect
import json
import random
import warnings
from collections import deque
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from smac.env import StarCraft2Env
from qmix import BaseMultiAgentEnv, EpisodeReplayBuffer, QMIXLearner
from json_collector import JSONCollector

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

VALID_MODES = (
    "vanilla",
    "vanilla_r",
    "anp",
    "anp_r",
    "anp_auto",
    "anp_auto_r",
    "anp_full_auto",
    "anp_full_auto_r",
)


class SMACWrapper(BaseMultiAgentEnv):
    def __init__(self, map_name: str = "3s5z", seed: Optional[int] = None):
        super().__init__()
        self.env = StarCraft2Env(map_name=map_name, seed=seed)
        env_info = self.env.get_env_info()

        self.n_agents = env_info["n_agents"]
        self.obs_dim = env_info["obs_shape"]
        self.n_actions = env_info["n_actions"]
        self.episode_limit = env_info["episode_limit"]
        self.state_dim = env_info["state_shape"]

    def reset(self) -> Tuple[List[np.ndarray], np.ndarray]:
        self.env.reset()
        obs_list = [np.array(o, dtype=np.float32) for o in self.env.get_obs()]
        state = np.array(self.env.get_state(), dtype=np.float32)
        return obs_list, state

    def step(
        self, actions: List[int]
    ) -> Tuple[float, bool, Dict[str, Any], List[np.ndarray], np.ndarray]:
        reward, terminated, env_info = self.env.step(actions)
        obs_list = [np.array(o, dtype=np.float32) for o in self.env.get_obs()]
        state = np.array(self.env.get_state(), dtype=np.float32)
        return float(reward), bool(terminated), env_info, obs_list, state

    def get_avail_agent_actions(self, agent_id: int) -> List[int]:
        try:
            return self.env.get_avail_agent_actions(agent_id)
        except Exception:
            avail = [0] * self.n_actions
            avail[0] = 1
            return avail

    def get_env_info(self) -> Dict[str, Any]:
        return {
            "n_agents": self.n_agents,
            "obs_dim": self.obs_dim,
            "state_dim": self.state_dim,
            "n_actions": self.n_actions,
            "episode_limit": self.episode_limit,
        }

    def close(self):
        self.env.close()


class VectorEpsilonQMIXLearner(QMIXLearner):
    def select_action(
        self,
        obs: List[np.ndarray],
        hidden_states: torch.Tensor,
        avail_actions: List[List[int]],
        epsilon: Union[float, np.ndarray, List[float]] = 0.0,
    ) -> Tuple[List[int], torch.Tensor, np.ndarray]:
        if np.isscalar(epsilon):
            eps_vec = np.full(self.n_agents, float(epsilon), dtype=np.float32)
        else:
            eps_vec = np.asarray(epsilon, dtype=np.float32)

        obs_tensor = torch.FloatTensor(np.array(obs)).unsqueeze(0).to(self.device)
        inputs = self._build_inputs(obs_tensor, 1).view(self.n_agents, -1)
        hidden_states = hidden_states.to(self.device)

        with torch.no_grad():
            q_vals, next_hidden = self.eval_rnn(inputs, hidden_states)
            q_vals = q_vals.cpu().numpy()

        actions = []
        for i in range(self.n_agents):
            avail = np.asarray(avail_actions[i])
            if np.random.rand() < eps_vec[i]:
                valid = np.where(avail == 1)[0]
                actions.append(int(np.random.choice(valid)))
            else:
                masked_q = np.where(avail == 1, q_vals[i], -1e9)
                actions.append(int(np.argmax(masked_q)))

        return actions, next_hidden, q_vals


class LazinessHeuristicProbe:
    """
    Rolling-average laziness probe with one-time healthy first-spike dismissal:
    - Maintains a step-level sliding window (window_size steps) to compute instantaneous L_i.
    - Maintains an episode-level rolling average (avg_window NOMINAL episodes) of L_i.
    - Dismisses ONLY the first laziness spike if the policy is currently healthy (not crashing),
      and stays armed without a long lockout so it immediately captures a genuine crash if the
      policy subsequently degrades.
    - Captures all subsequent laziness spikes (gated only by avg_L > threshold and win_rate_ceiling).
    """

    def __init__(
        self,
        n_agents: int,
        n_actions: int,
        window_size: int = 1000,
        beta: float = 1.0,
        threshold: float = 0.075,
        avg_window: int = 20,
        crash_wr_drop: float = 0.15,
        crash_delta_wr: float = 0.12,
        crash_wr_floor: float = 0.50,
        discovery_wr_delta: float = 0.08,
        discovery_score_delta: float = 1.0,
        dismiss_clear_episodes: Optional[int] = None,
    ):
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.window_size = window_size
        self.beta = beta
        self.threshold = threshold
        self.avg_window = max(1, int(avg_window))

        self.crash_wr_drop = float(crash_wr_drop)
        self.crash_delta_wr = float(crash_delta_wr)
        self.crash_wr_floor = float(crash_wr_floor)
        self.discovery_wr_delta = float(discovery_wr_delta)
        self.discovery_score_delta = float(discovery_score_delta)
        self.dismiss_clear_episodes = (
            max(1, int(dismiss_clear_episodes))
            if dismiss_clear_episodes is not None
            else self.avg_window
        )

        self.action_history = np.zeros((n_agents, window_size), dtype=np.int64)
        self.spread_history = np.zeros((n_agents, window_size), dtype=np.float32)
        self.alive_mask = np.zeros((n_agents, window_size), dtype=bool)

        self.global_ptr = 0
        self.filled_size = 0

        self.latest_L = np.zeros(n_agents, dtype=np.float32)
        self.L_history: deque = deque(maxlen=self.avg_window)
        self.latest_avg_L = np.zeros(n_agents, dtype=np.float32)

        self.flag_counts = np.zeros(n_agents, dtype=np.int64)
        self.detection_log: List[Dict[str, Any]] = []

        # Diagnostic telemetry buffers
        self.last_alive_rate = np.zeros(n_agents, dtype=np.float32)
        self.last_mean_spread = np.zeros(n_agents, dtype=np.float32)
        self.last_h = np.zeros(n_agents, dtype=np.float32)
        self.last_L_cond = np.zeros(n_agents, dtype=np.float32)
        self.alert_streak = 0
        self.ceiling_block_count = 0

        # One-time healthy first-spike dismissal state (persists across reset_history)
        self.healthy_dismiss_used = False
        self.healthy_dismiss_active = False
        self.healthy_dismiss_clear_streak = 0
        self.healthy_dismiss_count = 0
        self.last_decision = "NONE"
        self.last_reason = "NONE"

    def reset_history(self):
        """Resets sliding step window and rolling L_i average without resetting one-time dismissal memory."""
        self.global_ptr = 0
        self.filled_size = 0
        self.alive_mask.fill(False)
        self.latest_L.fill(0.0)
        self.L_history.clear()
        self.latest_avg_L.fill(0.0)
        self.last_alive_rate.fill(0.0)
        self.last_mean_spread.fill(0.0)
        self.last_h.fill(0.0)
        self.last_L_cond.fill(0.0)
        self.alert_streak = 0
        self.healthy_dismiss_active = False
        self.healthy_dismiss_clear_streak = 0
        self.last_decision = "NONE"
        self.last_reason = "NONE"

    def update_step(self, actions: List[int], q_vals: np.ndarray, avail_actions: List[List[int]]):
        idx = self.global_ptr % self.window_size

        for i in range(self.n_agents):
            avail = np.asarray(avail_actions[i])
            # In SMAC, action 0 (no-op) is only available when the unit is dead.
            if avail[0] == 1:
                self.alive_mask[i, idx] = False
                self.action_history[i, idx] = 0
                self.spread_history[i, idx] = 0.0
                continue

            self.alive_mask[i, idx] = True
            self.action_history[i, idx] = actions[i]

            valid_qs = q_vals[i][avail == 1]
            if len(valid_qs) > 1:
                spread = float(np.max(valid_qs) - np.mean(valid_qs))
            else:
                spread = 0.0
            self.spread_history[i, idx] = spread

        self.global_ptr += 1
        if self.filled_size < self.window_size:
            self.filled_size += 1

    def compute_L(self) -> np.ndarray:
        """Recalculates instantaneous latest_L and decomposed diagnostics from the step window."""
        if self.filled_size < self.window_size:
            return self.latest_L

        c_i = np.zeros(self.n_agents, dtype=np.float32)
        h_i = np.zeros(self.n_agents, dtype=np.float32)

        for i in range(self.n_agents):
            mask = self.alive_mask[i, :self.filled_size]
            n_alive = int(np.sum(mask))

            if n_alive == 0:
                self.last_alive_rate[i] = 0.0
                self.last_mean_spread[i] = 0.0
                c_i[i] = 0.0
                h_i[i] = 0.0
                continue

            alive_spreads = self.spread_history[i, :self.filled_size][mask]
            alive_rate = n_alive / float(self.filled_size)
            mean_spread = float(np.mean(alive_spreads))

            self.last_alive_rate[i] = alive_rate
            self.last_mean_spread[i] = mean_spread
            c_i[i] = alive_rate * mean_spread

            alive_actions = self.action_history[i, :self.filled_size][mask]
            counts = np.bincount(alive_actions, minlength=self.n_actions)
            probs = counts / float(n_alive)
            probs = probs[probs > 0]
            h_i[i] = float(-np.sum(probs * np.log(probs)))

        self.last_h = h_i.copy()
        max_c = float(np.max(c_i))
        max_ms = float(np.max(self.last_mean_spread))
        self.latest_L = (1.0 - (c_i / (max_c + 1e-5))) * np.exp(-self.beta * h_i)
        self.last_L_cond = (1.0 - (self.last_mean_spread / (max_ms + 1e-5))) * np.exp(-self.beta * h_i)
        return self.latest_L

    def record_episode(self) -> np.ndarray:
        """Call once per NOMINAL episode to update instantaneous L_i and the rolling average."""
        L_i = self.compute_L()
        if self.filled_size < self.window_size:
            return self.latest_avg_L

        self.L_history.append(L_i.copy())
        self.latest_avg_L = np.mean(np.asarray(self.L_history, dtype=np.float32), axis=0)
        return self.latest_avg_L

    def is_genuine_crash(
        self,
        curr_smoothed_wr: float,
        best_smoothed_wr: float,
        delta_win_rate: float,
        delta_eval_score: float,
    ) -> bool:
        """Distinguishes a genuine policy crash/stagnation from a healthy or actively climbing policy."""
        is_climbing = (
            (delta_win_rate >= self.discovery_wr_delta)
            or (delta_eval_score >= self.discovery_score_delta and delta_win_rate >= 0.0)
        )
        drawdown_crash = (best_smoothed_wr - curr_smoothed_wr) >= self.crash_wr_drop
        slope_crash = delta_win_rate <= -self.crash_delta_wr
        floor_crash = (curr_smoothed_wr < self.crash_wr_floor) and (not is_climbing)
        return bool(drawdown_crash or slope_crash or floor_crash)

    def check(
        self,
        episode: int,
        borderline: int = 1400,
        recent_win_rate: float = 0.0,
        win_rate_ceiling: float = 0.80,
        curr_smoothed_wr: float = 0.0,
        best_smoothed_wr: float = 0.0,
        delta_win_rate: float = 0.0,
        delta_eval_score: float = 0.0,
    ) -> Tuple[bool, int, np.ndarray, str]:
        if self.filled_size < self.window_size:
            self.alert_streak = 0
            self.last_decision = "NONE"
            self.last_reason = "WARMUP"
            return False, 0, self.latest_avg_L, "WARMUP"

        if len(self.L_history) < self.avg_window:
            max_agent = int(np.argmax(self.latest_avg_L)) if len(self.L_history) > 0 else 0
            self.alert_streak = 0
            self.last_decision = "NONE"
            self.last_reason = "AVG_WARMUP"
            return False, max_agent, self.latest_avg_L, "AVG_WARMUP"

        avg_L = self.latest_avg_L
        max_agent = int(np.argmax(avg_L))
        max_avg_L = float(avg_L[max_agent])

        if episode < borderline:
            self.last_decision = "NONE"
            self.last_reason = "PRE_BORDERLINE"
            return False, max_agent, avg_L, "PRE_BORDERLINE"

        # 1. Rolling-average threshold check
        if max_avg_L <= self.threshold:
            self.alert_streak = 0
            if self.healthy_dismiss_active:
                self.healthy_dismiss_clear_streak += 1
                if self.healthy_dismiss_clear_streak >= self.dismiss_clear_episodes:
                    self.healthy_dismiss_active = False
                    self.healthy_dismiss_clear_streak = 0
            self.last_decision = "NONE"
            self.last_reason = "BELOW_THRESHOLD"
            return False, max_agent, avg_L, "BELOW_THRESHOLD"

        self.alert_streak += 1
        self.healthy_dismiss_clear_streak = 0

        # 2. Win-rate ceiling guard
        if recent_win_rate >= win_rate_ceiling:
            self.ceiling_block_count += 1
            self.last_decision = "DISMISS"
            self.last_reason = "CEILING_BLOCK"
            return False, max_agent, avg_L, "CEILING_BLOCK"

        # 3. One-time healthy first-spike dismissal + immediate genuine-crash capture
        crashed = self.is_genuine_crash(
            curr_smoothed_wr=curr_smoothed_wr,
            best_smoothed_wr=best_smoothed_wr,
            delta_win_rate=delta_win_rate,
            delta_eval_score=delta_eval_score,
        )

        trigger_reason = "LAZINESS_SPIKE"
        if not self.healthy_dismiss_used:
            self.healthy_dismiss_used = True
            if not crashed:
                self.healthy_dismiss_active = True
                self.healthy_dismiss_count += 1
                self.last_decision = "DISMISS"
                self.last_reason = "HEALTHY_FIRST_DISMISS"
                self.detection_log.append({
                    "episode": episode,
                    "decision": "DISMISS",
                    "reason": "HEALTHY_FIRST_DISMISS",
                    "flagged_agent": max_agent,
                    "avg_L": max_avg_L,
                    "instant_L": float(self.latest_L[max_agent]),
                    "avg_window": int(self.avg_window),
                    "recent_win_rate": float(recent_win_rate),
                    "curr_smoothed_wr": float(curr_smoothed_wr),
                    "best_smoothed_wr": float(best_smoothed_wr),
                    "delta_win_rate": float(delta_win_rate),
                    "delta_eval_score": float(delta_eval_score),
                })
                return False, max_agent, avg_L, "HEALTHY_FIRST_DISMISS"
            trigger_reason = "FIRST_SPIKE_CRASH"
        elif self.healthy_dismiss_active:
            if not crashed:
                self.last_decision = "DISMISS"
                self.last_reason = "HEALTHY_FIRST_DISMISS"
                return False, max_agent, avg_L, "HEALTHY_FIRST_DISMISS"
            # Policy crashed while the first healthy spike was being held off -> capture immediately
            self.healthy_dismiss_active = False
            trigger_reason = "GENUINE_CRASH_CAPTURED"

        # 4. Trigger AnP (first genuine crash, or any subsequent laziness spike)
        self.flag_counts[max_agent] += 1
        self.last_decision = "TRIGGER"
        self.last_reason = trigger_reason
        self.detection_log.append({
            "episode": episode,
            "decision": "TRIGGER",
            "reason": trigger_reason,
            "flagged_agent": max_agent,
            "avg_L": max_avg_L,
            "instant_L": float(self.latest_L[max_agent]),
            "avg_window": int(self.avg_window),
            "L_cond": float(self.last_L_cond[max_agent]),
            "alive_rate": float(self.last_alive_rate[max_agent]),
            "mean_spread": float(self.last_mean_spread[max_agent]),
            "entropy": float(self.last_h[max_agent]),
            "alert_streak": int(self.alert_streak),
            "recent_win_rate": float(recent_win_rate),
            "curr_smoothed_wr": float(curr_smoothed_wr),
            "best_smoothed_wr": float(best_smoothed_wr),
            "delta_win_rate": float(delta_win_rate),
            "delta_eval_score": float(delta_eval_score),
        })

        return True, max_agent, avg_L, trigger_reason


def evaluate_greedy(
    env,
    learner,
    env_info,
    num_episodes: int = 20,
    anchor_rnn=None,
    anchor_target: Optional[int] = None,
) -> Dict[str, float]:
    n_agents = env_info["n_agents"]
    eval_rewards, eval_wins, eval_lens, eval_alive = [], [], [], []
    q_means, q_spreads = [], []
    anc_flips, anc_steps = 0, 0
    pert_flips, pert_steps = 0, 0

    for _ in range(num_episodes):
        obs, state = env.reset()
        hidden = learner.eval_rnn.init_hidden(n_agents).to(learner.device)
        anc_hidden = (
            anchor_rnn.init_hidden(n_agents).to(learner.device)
            if anchor_rnn is not None else None
        )
        ep_reward = 0.0
        won = False
        steps = 0

        for _ in range(env_info["episode_limit"]):
            avail = [env.get_avail_agent_actions(i) for i in range(n_agents)]
            actions, hidden, q_vals = learner.select_action(obs, hidden, avail, epsilon=0.0)

            anc_actions = None
            if anchor_rnn is not None:
                obs_t = torch.FloatTensor(np.array(obs)).unsqueeze(0).to(learner.device)
                inputs = learner._build_inputs(obs_t, 1).view(n_agents, -1)
                with torch.no_grad():
                    anc_q, anc_hidden = anchor_rnn(inputs, anc_hidden)
                    anc_q = anc_q.cpu().numpy()
                anc_actions = [
                    int(np.argmax(np.where(np.asarray(avail[i]) == 1, anc_q[i], -1e9)))
                    for i in range(n_agents)
                ]

            for i in range(n_agents):
                av = np.asarray(avail[i])
                if av[0] == 1:
                    continue
                valid_q = q_vals[i][av == 1]
                q_means.append(float(np.max(valid_q)))
                if len(valid_q) > 1:
                    q_spreads.append(float(np.max(valid_q) - np.mean(valid_q)))

                if anc_actions is not None:
                    flipped = int(actions[i] != anc_actions[i])
                    if i == anchor_target:
                        pert_flips += flipped
                        pert_steps += 1
                    else:
                        anc_flips += flipped
                        anc_steps += 1

            reward, terminated, info, next_obs, next_state = env.step(actions)
            ep_reward += reward
            obs, state = next_obs, next_state
            steps += 1
            if terminated:
                won = bool(info.get("battle_won", False))
                break

        final_avail = [env.get_avail_agent_actions(i) for i in range(n_agents)]
        alive_cnt = sum(1 for a in final_avail if a[0] == 0)

        eval_rewards.append(ep_reward)
        eval_wins.append(float(won))
        eval_lens.append(steps)
        eval_alive.append(alive_cnt)

    return {
        "eval_score": float(np.mean(eval_rewards)),
        "win_rate": float(np.mean(eval_wins)),
        "ep_len": float(np.mean(eval_lens)),
        "allies_alive": float(np.mean(eval_alive)),
        "q_mean": float(np.mean(q_means)) if q_means else 0.0,
        "q_spread": float(np.mean(q_spreads)) if q_spreads else 0.0,
        "flip_anc": (anc_flips / anc_steps) if anc_steps > 0 else 0.0,
        "flip_pert": (pert_flips / pert_steps) if pert_steps > 0 else 0.0,
    }


def _collect_safe(collector: JSONCollector, accept_kwargs: bool, allowed_params: set, payload: Dict[str, Any]):
    if accept_kwargs:
        collector.collect(**payload)
    else:
        filtered = {k: v for k, v in payload.items() if k in allowed_params}
        collector.collect(**filtered)


def run_experiment(
    mode: str,
    map_name: str = "2s3z",
    seed: int = 11,
    total_episodes: int = 4500,
    explore_stop: int = 1360,
    pulse_start_pct: float = 0.500,
    pulse_duration_pct: float = 0.010,
    auto_threshold: float = 0.075,
    auto_borderline: int = 1400,
    auto_pulse_duration: int = 200,
    pulse_max_count: int = 3,
    min_pulse_gap: int = 800,
    phi: float = 1.8,
    avg_window: int = 20,
    win_rate_ceiling: float = 0.80,
    crash_wr_drop: float = 0.15,
    crash_delta_wr: float = 0.12,
    crash_wr_floor: float = 0.50,
    discovery_wr_delta: float = 0.08,
    discovery_score_delta: float = 1.0,
    reset_probe_at_explore_stop: bool = True,
):
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {VALID_MODES}.")

    use_anp = mode in ["anp", "anp_r", "anp_auto", "anp_auto_r", "anp_full_auto", "anp_full_auto_r"]
    use_elite = mode in ["vanilla_r", "anp_r", "anp_auto_r", "anp_full_auto_r"]
    is_auto = mode in ["anp_auto", "anp_auto_r", "anp_full_auto", "anp_full_auto_r"]

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    env = SMACWrapper(map_name=map_name, seed=seed)
    env_info = env.get_env_info()

    tag = f"qmix_{mode}_seed{seed}_{map_name}"
    collector = JSONCollector(tag)
    collect_sig = inspect.signature(collector.collect)
    collect_accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in collect_sig.parameters.values()
    )
    collect_allowed_params = set(collect_sig.parameters.keys())

    probe = LazinessHeuristicProbe(
        n_agents=env_info["n_agents"],
        n_actions=env_info["n_actions"],
        window_size=1000,
        beta=1.0,
        threshold=auto_threshold,
        avg_window=avg_window,
        crash_wr_drop=crash_wr_drop,
        crash_delta_wr=crash_delta_wr,
        crash_wr_floor=crash_wr_floor,
        discovery_wr_delta=discovery_wr_delta,
        discovery_score_delta=discovery_score_delta,
    )

    if is_auto:
        injection_start = total_episodes + 1
        injection_end = total_episodes + 1
    elif use_anp:
        injection_start = min(int(total_episodes * pulse_start_pct), total_episodes)
        injection_end = min(injection_start + int(total_episodes * pulse_duration_pct), total_episodes)
    else:
        injection_start = auto_borderline
        injection_end = total_episodes + 1

    target_agent = None
    last_target_agent = None

    print("\n" + "#" * 70)
    print(f"STARTING RUN: Map={map_name} | Mode={mode.upper()} | Auto={is_auto} | Reservoir={use_elite} | Seed={seed}")
    if is_auto:
        print(
            f"Auto Gate -> Avg({avg_window}) L_i>{auto_threshold} | Borderline: Ep {auto_borderline} | "
            f"Ceiling: {win_rate_ceiling:.2f}"
        )
        print(
            f"First-Spike Rule -> Dismiss 1st ONLY if healthy; Crash if drop>={crash_wr_drop:.2f} "
            f"or dWR<=-{crash_delta_wr:.2f} or (smoothWR<{crash_wr_floor:.2f} & not climbing)"
        )
        print(
            f"Pulse Settings -> Duration: {auto_pulse_duration} Eps | Max Count (K): {pulse_max_count} | "
            f"Gap: {min_pulse_gap} | phi: {phi}"
        )
    elif use_anp:
        print(f"Horizon: {total_episodes} | Static Pulse Window: [{injection_start}, {injection_end}]")
    else:
        print(f"Horizon: {total_episodes} | Nominal Explore Stop: Ep {explore_stop}")
    print("#" * 70 + "\n")

    base_lr = 0.001
    train_steps_per_episode = 1
    batch_size = 32

    learner = VectorEpsilonQMIXLearner(env_info=env_info, lr=base_lr, target_update_interval=200)

    buffer = EpisodeReplayBuffer(
        capacity=2500,
        episode_limit=env_info["episode_limit"],
        n_agents=env_info["n_agents"],
        obs_dim=env_info["obs_dim"],
        state_dim=env_info["state_dim"],
        n_actions=env_info["n_actions"],
    )

    elite_buffer = None
    if use_elite:
        elite_buffer = EpisodeReplayBuffer(
            capacity=500,
            episode_limit=env_info["episode_limit"],
            n_agents=env_info["n_agents"],
            obs_dim=env_info["obs_dim"],
            state_dim=env_info["state_dim"],
            n_actions=env_info["n_actions"],
        )

    # Telemetry & crash-detection state
    elite_meta = deque(maxlen=500)
    anchor_rnn = None
    anchor_target = None
    prev_params = torch.cat([p.detach().flatten().cpu() for p in learner.eval_rnn.parameters()])
    recent_losses: List[float] = []

    eval_wr_history: deque = deque(maxlen=6)
    eval_score_history: deque = deque(maxlen=6)
    curr_smoothed_wr = 0.0
    best_smoothed_wr = 0.0
    delta_win_rate = 0.0
    delta_eval_score = 0.0

    eval_stats = {
        "eval_score": 0.0,
        "win_rate": 0.0,
        "ep_len": 0.0,
        "allies_alive": 0.0,
        "q_mean": 0.0,
        "q_spread": 0.0,
        "flip_anc": 0.0,
        "flip_pert": 0.0,
    }

    episode_rewards: List[float] = []
    intervention_active = False
    cooldown_active = False
    first_injection_start = None
    eval_score = 0.0
    win_rate = 0.0
    pulse_count = 0
    cooldown_episodes = 200
    reward_threshold = 9.3
    peak_track_start = min(500, auto_borderline // 2)

    for episode in range(total_episodes):
        if episode < explore_stop:
            current_nominal_eps = max(0.05, 1.0 - (0.95 * (episode / explore_stop)))
        else:
            current_nominal_eps = 0.05

        cooldown_end = injection_end + cooldown_episodes
        refractory_end = cooldown_end + min_pulse_gap

        is_in_pulse = use_anp and (injection_start <= episode < injection_end)
        is_post_pulse_cooldown = use_anp and (pulse_count > 0) and (injection_end <= episode < cooldown_end)
        is_in_refractory = use_anp and (pulse_count > 0) and (cooldown_end <= episode < refractory_end)

        # 1. Action exploration scheduling (AnP Rollout Interface)
        if is_in_pulse:
            if not intervention_active:
                if not is_auto and target_agent is None:
                    ref_L = probe.latest_avg_L if len(probe.L_history) > 0 else probe.latest_L
                    if np.max(ref_L) > 0:
                        target_agent = int(np.argmax(ref_L))
                    else:
                        target_agent = int(np.random.randint(0, env_info["n_agents"]))
                    pulse_count += 1
                    if first_injection_start is None:
                        first_injection_start = episode

                anchor_rnn = copy.deepcopy(learner.eval_rnn).to(learner.device)
                anchor_rnn.eval()
                anchor_target = target_agent

                print("\n" + "=" * 60)
                if is_auto:
                    print(
                        f">>> [AUTO TRIGGER #{pulse_count}/{pulse_max_count} ({probe.last_reason})]: "
                        f"Avg({avg_window}) L_i>{auto_threshold}. Targeting Agent {target_agent} at Ep {episode}"
                    )
                else:
                    print(
                        f">>> [SUPERVISOR TRIGGER]: Injecting Rank-1 Yank Vector (Agent {target_agent}) at Ep {episode}"
                    )
                print(f">>> M=1 Exploration Active (phi={phi}) | N-1 Strictly Anchored (Greedy)")
                print("=" * 60 + "\n")
                intervention_active = True
                cooldown_active = False

            progress = (episode - injection_start) / max(1, (injection_end - injection_start))
            pulse_epsilon = 0.05 + 0.25 * ((1.0 - progress) ** phi)

            eps_vec = np.zeros(env_info["n_agents"], dtype=np.float32)
            eps_vec[target_agent] = pulse_epsilon
            status = "PULSE"

        elif is_post_pulse_cooldown:
            if intervention_active:
                print("\n" + "=" * 60)
                print(
                    f">>> [SUPERVISOR RELEASE]: Pulse #{pulse_count} Completed at Ep {episode}. "
                    f"Starting Smooth Un-Anchor Ramp (phi={phi})"
                )
                print("=" * 60 + "\n")
                intervention_active = False
                cooldown_active = True
                last_target_agent = target_agent
                target_agent = None

            cooldown_progress = (episode - injection_end) / max(1, cooldown_episodes)
            anchor_release_eps = current_nominal_eps * (cooldown_progress ** phi)

            eps_vec = np.full(env_info["n_agents"], anchor_release_eps, dtype=np.float32)
            if last_target_agent is not None:
                eps_vec[last_target_agent] = current_nominal_eps
            status = "COOLDOWN"

        else:
            if intervention_active or cooldown_active:
                intervention_active = False
                cooldown_active = False
                last_target_agent = target_agent
                target_agent = None
                anchor_rnn = None
                anchor_target = None
                probe.reset_history()

            # Flush pre-exploitation high-epsilon steps once epsilon hits its floor
            if reset_probe_at_explore_stop and is_auto and episode == explore_stop:
                probe.reset_history()

            eps_vec = np.full(env_info["n_agents"], current_nominal_eps, dtype=np.float32)
            status = "NOMINAL"

        # 2. Environment rollout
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
        total_reward = 0.0
        step = 0
        won = False

        while step < env_info["episode_limit"]:
            avail = [env.get_avail_agent_actions(i) for i in range(env_info["n_agents"])]
            ep_data["obs"][step] = np.array(obs)
            ep_data["states"][step] = np.array(state)
            ep_data["avail_actions"][step] = np.array(avail)

            actions, hidden, q_vals = learner.select_action(obs, hidden, avail, epsilon=eps_vec)

            if status == "NOMINAL":
                probe.update_step(actions, q_vals, avail)

            reward, terminated, info, next_obs, next_state = env.step(actions)

            truncated = (step + 1 >= env_info["episode_limit"]) or info.get("episode_limit", False)
            true_terminated = terminated and not truncated

            ep_data["actions"][step] = actions
            ep_data["rewards"][step] = reward
            ep_data["terminated"][step] = float(true_terminated)
            ep_data["filled"][step] = 1.0

            total_reward += reward
            obs, state = next_obs, next_state
            step += 1
            if terminated:
                won = bool(info.get("battle_won", False))
                break

        ep_data["obs"][step] = np.array(obs)
        ep_data["states"][step] = np.array(state)
        ep_data["avail_actions"][step] = np.array(
            [env.get_avail_agent_actions(i) for i in range(env_info["n_agents"])]
        )

        buffer.insert(ep_data)
        episode_rewards.append(total_reward)

        # Update rolling average L_i once per NOMINAL episode
        if status == "NOMINAL":
            probe.record_episode()

        # 3. Automated AnP trigger / healthy-first-spike dismissal check
        has_runway = (episode + 1 + auto_pulse_duration) <= total_episodes
        gate_reason = "NONE"
        if (
            is_auto
            and episode >= auto_borderline
            and status == "NOMINAL"
            and not is_in_refractory
            and has_runway
            and pulse_count < pulse_max_count
        ):
            is_flagged, max_agent, _, gate_reason = probe.check(
                episode=episode,
                borderline=auto_borderline,
                recent_win_rate=win_rate,
                win_rate_ceiling=win_rate_ceiling,
                curr_smoothed_wr=curr_smoothed_wr,
                best_smoothed_wr=best_smoothed_wr,
                delta_win_rate=delta_win_rate,
                delta_eval_score=delta_eval_score,
            )
            if is_flagged:
                injection_start = episode + 1
                injection_end = min(injection_start + auto_pulse_duration, total_episodes)
                target_agent = max_agent
                pulse_count += 1
                if first_injection_start is None:
                    first_injection_start = injection_start

        # 4. Experience replay sampling
        can_collect_elite = (
            (first_injection_start is not None and episode >= first_injection_start)
            if use_anp
            else (episode >= auto_borderline)
        )
        if use_elite and can_collect_elite and won and (total_reward >= reward_threshold):
            elite_buffer.insert(ep_data)
            final_alive = sum(
                1 for i in range(env_info["n_agents"]) if ep_data["avail_actions"][step][i][0] == 0
            )
            elite_meta.append((status, float(total_reward), int(final_alive)))

        if buffer.size >= batch_size:
            for _ in range(train_steps_per_episode):
                if use_elite and (episode >= injection_start) and (elite_buffer.size >= 40):
                    n_elite = min(4, elite_buffer.size)
                    n_nominal = batch_size - n_elite

                    nom_batch = buffer.sample(n_nominal)
                    elite_batch = elite_buffer.sample(n_elite)

                    batch = {}
                    for k in nom_batch.keys():
                        batch[k] = torch.cat([nom_batch[k], elite_batch[k]], dim=0)
                    loss_out = learner.train_step(batch)
                else:
                    loss_out = learner.train_step(buffer.sample(batch_size))

                if isinstance(loss_out, (int, float, np.floating)):
                    recent_losses.append(float(loss_out))
                elif torch.is_tensor(loss_out):
                    recent_losses.append(float(loss_out.detach().item()))

        avg_ready = len(probe.L_history) >= probe.avg_window
        if intervention_active:
            status_tag = f"PULSE(A{target_agent})"
        elif cooldown_active:
            status_tag = "COOLDOWN"
        elif is_in_refractory:
            status_tag = "REFRACT"
        elif is_auto and gate_reason == "HEALTHY_FIRST_DISMISS":
            status_tag = "DISMISSED"
        elif is_auto and avg_ready and np.max(probe.latest_avg_L) > auto_threshold:
            status_tag = "L_i ALERT"
        else:
            status_tag = status

        # 5. Checkpoint evaluation & extended telemetry
        ckpt_diag_line = None
        if (episode + 1) % 25 == 0:
            eval_stats = evaluate_greedy(
                env,
                learner,
                env_info,
                num_episodes=20,
                anchor_rnn=anchor_rnn,
                anchor_target=anchor_target,
            )
            eval_score = eval_stats["eval_score"]
            win_rate = eval_stats["win_rate"]

            # Smoothed 3-checkpoint eval stats & 3-vs-3 trend for crash detection
            eval_wr_history.append(win_rate)
            eval_score_history.append(eval_score)
            wr_list = list(eval_wr_history)
            sc_list = list(eval_score_history)
            curr_smoothed_wr = float(np.mean(wr_list[-3:])) if len(wr_list) >= 3 else float(win_rate)
            if (episode + 1) >= peak_track_start:
                best_smoothed_wr = max(best_smoothed_wr, curr_smoothed_wr)

            if len(wr_list) >= 4:
                mid = len(wr_list) // 2
                delta_win_rate = float(np.mean(wr_list[mid:]) - np.mean(wr_list[:mid]))
                delta_eval_score = float(np.mean(sc_list[mid:]) - np.mean(sc_list[:mid]))
            else:
                delta_win_rate = 0.0
                delta_eval_score = 0.0

            avg_train_25 = float(np.mean(episode_rewards[-25:]))
            is_pulse_active = bool(status == "PULSE")

            curr_params = torch.cat([p.detach().flatten().cpu() for p in learner.eval_rnn.parameters()])
            param_delta = float(torch.norm(curr_params - prev_params).item())
            prev_params = curr_params
            avg_loss = float(np.mean(recent_losses)) if recent_losses else -1.0
            recent_losses.clear()

            ref_L = probe.latest_avg_L if len(probe.L_history) > 0 else probe.latest_L
            top_a = int(np.argmax(ref_L))
            current_max_L = float(probe.latest_L[top_a])
            current_avg_L = float(probe.latest_avg_L[top_a])
            sorted_L = np.sort(ref_L)
            l_margin = float(sorted_L[-1] - sorted_L[-2]) if len(sorted_L) > 1 else current_avg_L
            top_alive = float(probe.last_alive_rate[top_a])
            top_spread = float(probe.last_mean_spread[top_a])
            top_h = float(probe.last_h[top_a])
            top_L_cond = float(probe.last_L_cond[top_a])

            el_nom = sum(1 for s, _, _ in elite_meta if s == "NOMINAL")
            el_pul = sum(1 for s, _, _ in elite_meta if s == "PULSE")
            el_cld = sum(1 for s, _, _ in elite_meta if s == "COOLDOWN")
            el_avg_r = float(np.mean([r for _, r, _ in elite_meta])) if elite_meta else 0.0
            el_avg_alive = float(np.mean([a for _, _, a in elite_meta])) if elite_meta else 0.0

            payload = {
                "episode": episode,
                "total_episodes": total_episodes,
                "status": status,
                "status_tag": status_tag,
                "avg_train": avg_train_25,
                "eval_score": eval_score,
                "win_rate": win_rate,
                "curr_smoothed_wr": curr_smoothed_wr,
                "best_smoothed_wr": best_smoothed_wr,
                "delta_win_rate": delta_win_rate,
                "delta_eval_score": delta_eval_score,
                "epsilon": float(np.max(eps_vec)),
                "is_pulse": is_pulse_active,
                "max_L": current_max_L,
                "avg_L": current_avg_L,
                "avg_window_fill": len(probe.L_history),
                "lazy_agent": top_a,
                "L_cond": top_L_cond,
                "L_margin": l_margin,
                "top_alive_rate": top_alive,
                "top_mean_spread": top_spread,
                "top_entropy": top_h,
                "alert_streak": int(probe.alert_streak),
                "ceiling_blocks": int(probe.ceiling_block_count),
                "healthy_dismissals": int(probe.healthy_dismiss_count),
                "last_decision": probe.last_decision,
                "last_reason": probe.last_reason,
                "eval_ep_len": eval_stats["ep_len"],
                "eval_allies_alive": eval_stats["allies_alive"],
                "eval_q_mean": eval_stats["q_mean"],
                "eval_q_spread": eval_stats["q_spread"],
                "flip_anc": eval_stats["flip_anc"],
                "flip_pert": eval_stats["flip_pert"],
                "elite_nom": el_nom,
                "elite_pul": el_pul,
                "elite_cld": el_cld,
                "elite_avg_r": el_avg_r,
                "elite_avg_alive": el_avg_alive,
                "param_delta": param_delta,
                "train_loss": avg_loss,
            }
            _collect_safe(collector, collect_accepts_kwargs, collect_allowed_params, payload)

            loss_str = f" loss:{avg_loss:.4f}" if avg_loss >= 0.0 else ""
            ckpt_diag_line = (
                f"    -> A{top_a}[avgL:{current_avg_L:.3f}({len(probe.L_history)}/{probe.avg_window}) "
                f"instL:{current_max_L:.3f} alive:{top_alive:.2f} spr:{top_spread:.2f} H:{top_h:.2f} "
                f"Lc:{top_L_cond:.3f} dL:{l_margin:.3f} strk:{probe.alert_streak} blk:{probe.ceiling_block_count} "
                f"hdsm:{probe.healthy_dismiss_count}] | "
                f"Gate[{probe.last_decision}:{probe.last_reason} smWR:{curr_smoothed_wr:.2f}/{best_smoothed_wr:.2f} "
                f"dWR:{delta_win_rate:+.2f} dSc:{delta_eval_score:+.2f}] | "
                f"Eval[alive:{eval_stats['allies_alive']:.2f} len:{eval_stats['ep_len']:.1f} "
                f"Q:{eval_stats['q_mean']:.2f} Qspr:{eval_stats['q_spread']:.2f}] | "
                f"Flip[anc:{eval_stats['flip_anc'] * 100:4.1f}% pert:{eval_stats['flip_pert'] * 100:4.1f}%] | "
                f"El[N:{el_nom} P:{el_pul} C:{el_cld} r:{el_avg_r:.1f} alv:{el_avg_alive:.2f}] | "
                f"dW:{param_delta:.3f}{loss_str}"
            )

        # 6. Console progress stream
        avg_train = float(np.mean(episode_rewards[-25:])) if episode_rewards else 0.0
        disp_eps = float(np.max(eps_vec))
        elite_disp = f"{elite_buffer.size:03d}/500" if use_elite else "OFF"

        if probe.filled_size >= probe.window_size and len(probe.L_history) > 0:
            disp_a = int(np.argmax(probe.latest_avg_L))
            l_max_disp = f"{probe.latest_avg_L[disp_a]:.3f}(A{disp_a})"
        else:
            l_max_disp = f"{probe.filled_size}/{probe.window_size}"

        print(
            f"\rEp {episode + 1:04d}/{total_episodes} [{status_tag:9s}] | "
            f"avgL: {l_max_disp:>9s} | "
            f"Train: {avg_train:5.2f} | Eval Reward: {eval_score:5.2f} | "
            f"Win Rate: {win_rate * 100:5.1f}% | Elite: {elite_disp} | Epsilon: {disp_eps:.3f}",
            end="",
            flush=True,
        )

        if (episode + 1) % 25 == 0:
            print()
            if ckpt_diag_line is not None:
                print(ckpt_diag_line)

    env.close()
    print(f"\nFinished run for mode: {mode.upper()}\n")
    collector.close()

    if is_auto:
        with open(f"{tag}_gates.json", "w", encoding="utf-8") as f:
            json.dump(probe.detection_log, f, indent=2)


if __name__ == "__main__":
    mode = "anp_auto"  # vanilla[_r], anp[_r], anp_auto[_r], anp_full_auto[_r]
    map_name = "2s3z"
    seed = 11
    total_episodes = 4500
    explore_stop = 1360

    pulse_start_pct = 0.500
    pulse_duration_pct = 0.010

    auto_threshold = 0.075
    auto_borderline = 1400
    auto_pulse_duration = 200
    pulse_max_count = 3
    min_pulse_gap = 800
    phi = 1.8

    avg_window = 20
    win_rate_ceiling = 0.80
    crash_wr_drop = 0.15
    crash_delta_wr = 0.12
    crash_wr_floor = 0.50

    run_experiment(
        mode=mode,
        map_name=map_name,
        seed=seed,
        total_episodes=total_episodes,
        explore_stop=explore_stop,
        pulse_start_pct=pulse_start_pct,
        pulse_duration_pct=pulse_duration_pct,
        auto_threshold=auto_threshold,
        auto_borderline=auto_borderline,
        auto_pulse_duration=auto_pulse_duration,
        pulse_max_count=pulse_max_count,
        min_pulse_gap=min_pulse_gap,
        phi=phi,
        avg_window=avg_window,
        win_rate_ceiling=win_rate_ceiling,
        crash_wr_drop=crash_wr_drop,
        crash_delta_wr=crash_delta_wr,
        crash_wr_floor=crash_wr_floor,
    )
