import copy
import inspect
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

VALID_MODES = ("vanilla", "anp_full_auto")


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
    def __init__(
        self,
        n_agents: int,
        n_actions: int,
        window_size: int = 1000,
        beta: float = 1.0,
        threshold: float = 0.75,
        persist_episodes: int = 20,
        discovery_wr_delta: float = 0.05,
        discovery_score_delta: float = 0.5,
    ):
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.window_size = window_size
        self.beta = beta
        self.threshold = threshold
        self.persist_episodes = persist_episodes
        self.discovery_wr_delta = discovery_wr_delta
        self.discovery_score_delta = discovery_score_delta

        self.action_history = np.zeros((n_agents, window_size), dtype=np.int64)
        self.spread_history = np.zeros((n_agents, window_size), dtype=np.float32)
        self.alive_mask = np.zeros((n_agents, window_size), dtype=bool)

        self.global_ptr = 0
        self.filled_size = 0

        self.latest_L = np.zeros(n_agents, dtype=np.float32)
        self.flag_counts = np.zeros(n_agents, dtype=np.int64)
        self.detection_log: List[Dict[str, Any]] = []

        # Diagnostic & full-auto gating state
        self.last_alive_rate = np.zeros(n_agents, dtype=np.float32)
        self.last_mean_spread = np.zeros(n_agents, dtype=np.float32)
        self.last_h = np.zeros(n_agents, dtype=np.float32)
        self.last_L_cond = np.zeros(n_agents, dtype=np.float32)

        self.alert_streak = 0
        self.streak_agent: Optional[int] = None
        self.ceiling_block_count = 0
        self.discovery_dismiss_count = 0
        self.last_decision = "NONE"
        self.last_reason = "NONE"

    def reset_history(self):
        self.global_ptr = 0
        self.filled_size = 0
        self.alive_mask.fill(False)
        self.latest_L.fill(0.0)
        self.last_alive_rate.fill(0.0)
        self.last_mean_spread.fill(0.0)
        self.last_h.fill(0.0)
        self.last_L_cond.fill(0.0)
        self.alert_streak = 0
        self.streak_agent = None

    def update_step(self, actions: List[int], q_vals: np.ndarray, avail_actions: List[List[int]]):
        idx = self.global_ptr % self.window_size

        for i in range(self.n_agents):
            avail = np.asarray(avail_actions[i])
            if avail[0] == 1:
                self.alive_mask[i, idx] = False
                self.action_history[i, idx] = 0
                self.spread_history[i, idx] = 0.0
                continue

            self.alive_mask[i, idx] = True
            self.action_history[i, idx] = actions[i]

            valid_qs = q_vals[i][avail == 1]
            spread = float(np.max(valid_qs) - np.mean(valid_qs)) if len(valid_qs) > 1 else 0.0
            self.spread_history[i, idx] = spread

        self.global_ptr += 1
        if self.filled_size < self.window_size:
            self.filled_size += 1

    def compute_L(self) -> np.ndarray:
        """Recalculates latest_L and decomposed diagnostics using the current sliding window."""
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

    def check(
        self,
        episode: int,
        borderline: int = 1600,
        recent_win_rate: float = 0.0,
        win_rate_ceiling: float = 0.80,
        delta_win_rate: float = 0.0,
        delta_eval_score: float = 0.0,
    ) -> Tuple[bool, int, np.ndarray, str]:
        L_i = self.compute_L()
        if self.filled_size < self.window_size:
            self.alert_streak = 0
            self.streak_agent = None
            return False, 0, self.latest_L, "WARMUP"

        max_agent = int(np.argmax(L_i))
        max_L = float(L_i[max_agent])
        above_thresh = bool(max_L > self.threshold)

        # Track consecutive episodes where the SAME agent stays above threshold
        if above_thresh:
            if self.streak_agent == max_agent:
                self.alert_streak += 1
            else:
                self.streak_agent = max_agent
                self.alert_streak = 1
        else:
            self.alert_streak = 0
            self.streak_agent = None
            return False, max_agent, L_i, "BELOW_THRESHOLD"

        if episode < borderline:
            return False, max_agent, L_i, "PRE_BORDERLINE"

        if recent_win_rate >= win_rate_ceiling:
            self.ceiling_block_count += 1
            self.last_decision = "DISMISS"
            self.last_reason = "CEILING_BLOCK"
            return False, max_agent, L_i, "CEILING_BLOCK"

        # 1. Persistence gate: dismiss one-off spikes
        if self.alert_streak < self.persist_episodes:
            self.last_decision = "DISMISS"
            self.last_reason = "TRANSIENT_SPIKE"
            return False, max_agent, L_i, "TRANSIENT_SPIKE"

        # 2. Momentum / genuine discovery veto: team is already climbing
        if (delta_win_rate >= self.discovery_wr_delta) or (delta_eval_score >= self.discovery_score_delta):
            self.discovery_dismiss_count += 1
            self.last_decision = "DISMISS"
            self.last_reason = "DISCOVERY_VETO"
            self.detection_log.append({
                "episode": episode,
                "decision": "DISMISS",
                "reason": "DISCOVERY_VETO",
                "flagged_agent": max_agent,
                "max_L": max_L,
                "delta_win_rate": float(delta_win_rate),
                "delta_eval_score": float(delta_eval_score),
                "alert_streak": int(self.alert_streak),
            })
            return False, max_agent, L_i, "DISCOVERY_VETO"

        # Passed all gates -> genuine persistent laziness
        self.flag_counts[max_agent] += 1
        self.last_decision = "TRIGGER"
        self.last_reason = "PERSISTENT_LAZY"
        self.detection_log.append({
            "episode": episode,
            "decision": "TRIGGER",
            "reason": "PERSISTENT_LAZY",
            "flagged_agent": max_agent,
            "max_L": max_L,
            "L_cond": float(self.last_L_cond[max_agent]),
            "alive_rate": float(self.last_alive_rate[max_agent]),
            "mean_spread": float(self.last_mean_spread[max_agent]),
            "entropy": float(self.last_h[max_agent]),
            "delta_win_rate": float(delta_win_rate),
            "delta_eval_score": float(delta_eval_score),
            "alert_streak": int(self.alert_streak),
        })

        return True, max_agent, L_i, "PERSISTENT_LAZY"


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
    auto_threshold: float = 0.10,
    auto_borderline: int = 1400,
    auto_pulse_duration: int = 200,
    pulse_max_count: int = 3,
    min_pulse_gap: int = 800,
    phi: float = 1.8,
    persist_episodes: int = 20,
    discovery_wr_delta: float = 0.05,
    discovery_score_delta: float = 0.5,
):
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {VALID_MODES}.")

    is_full_auto = mode == "anp_full_auto"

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
        persist_episodes=persist_episodes,
        discovery_wr_delta=discovery_wr_delta,
        discovery_score_delta=discovery_score_delta,
    )

    injection_start = total_episodes + 1
    injection_end = total_episodes + 1
    target_agent = None
    last_target_agent = None

    print("\n" + "#" * 70)
    print(f"STARTING RUN: Map={map_name} | Mode={mode.upper()} | Seed={seed}")
    if is_full_auto:
        print(
            f"Full-Auto Gate -> L_i>{auto_threshold} | Borderline: Ep {auto_borderline} | "
            f"Persist: {persist_episodes} eps | Discovery Veto: dWR>={discovery_wr_delta} or dScore>={discovery_score_delta}"
        )
        print(f"Pulse Settings -> Duration: {auto_pulse_duration} Eps | Max Count (K): {pulse_max_count} | Gap: {min_pulse_gap}")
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

    # Telemetry & trend state
    anchor_rnn = None
    anchor_target = None
    prev_params = torch.cat([p.detach().flatten().cpu() for p in learner.eval_rnn.parameters()])
    recent_losses: List[float] = []
    eval_wr_history: deque = deque(maxlen=4)
    eval_score_history: deque = deque(maxlen=4)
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
    eval_score = 0.0
    win_rate = 0.0
    pulse_count = 0
    cooldown_episodes = 200

    for episode in range(total_episodes):
        if episode < explore_stop:
            current_nominal_eps = max(0.05, 1.0 - (0.95 * (episode / explore_stop)))
        else:
            current_nominal_eps = 0.05

        cooldown_end = injection_end + cooldown_episodes
        refractory_end = cooldown_end + min_pulse_gap

        is_in_pulse = is_full_auto and (injection_start <= episode < injection_end)
        is_post_pulse_cooldown = is_full_auto and (pulse_count > 0) and (injection_end <= episode < cooldown_end)
        is_in_refractory = is_full_auto and (pulse_count > 0) and (cooldown_end <= episode < refractory_end)

        # 1. Action exploration scheduling
        if is_in_pulse:
            if not intervention_active:
                anchor_rnn = copy.deepcopy(learner.eval_rnn).to(learner.device)
                anchor_rnn.eval()
                anchor_target = target_agent

                print("\n" + "=" * 60)
                print(
                    f">>> [FULL-AUTO TRIGGER #{pulse_count}/{pulse_max_count}]: "
                    f"Persistent Laziness Confirmed. Targeting Agent {target_agent} at Ep {episode}"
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
                    f">>> [FULL-AUTO RELEASE]: Pulse #{pulse_count} Completed at Ep {episode}. "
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
                break

        ep_data["obs"][step] = np.array(obs)
        ep_data["states"][step] = np.array(state)
        ep_data["avail_actions"][step] = np.array(
            [env.get_avail_agent_actions(i) for i in range(env_info["n_agents"])]
        )

        buffer.insert(ep_data)
        episode_rewards.append(total_reward)

        # 3. Full-Auto trigger / dismissal check
        has_runway = (episode + 1 + auto_pulse_duration) <= total_episodes
        gate_reason = "NONE"
        if (
            is_full_auto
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
                delta_win_rate=delta_win_rate,
                delta_eval_score=delta_eval_score,
            )
            if is_flagged:
                injection_start = episode + 1
                injection_end = min(injection_start + auto_pulse_duration, total_episodes)
                target_agent = max_agent
                pulse_count += 1

        # 4. Experience replay training (pure uniform sampling, no elite reservoir)
        if buffer.size >= batch_size:
            for _ in range(train_steps_per_episode):
                loss_out = learner.train_step(buffer.sample(batch_size))
                if isinstance(loss_out, (int, float, np.floating)):
                    recent_losses.append(float(loss_out))
                elif torch.is_tensor(loss_out):
                    recent_losses.append(float(loss_out.detach().item()))

        probe.compute_L()

        if intervention_active:
            status_tag = f"PULSE(A{target_agent})"
        elif cooldown_active:
            status_tag = "COOLDOWN"
        elif is_in_refractory:
            status_tag = "REFRACT"
        elif is_full_auto and gate_reason == "DISCOVERY_VETO":
            status_tag = "DISMISSED"
        elif is_full_auto and np.max(probe.latest_L) > auto_threshold:
            status_tag = "L_i ALERT"
        else:
            status_tag = status

        # 5. Checkpoint evaluation & telemetry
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

            # Update short-horizon trend for discovery veto
            if len(eval_wr_history) > 0:
                delta_win_rate = win_rate - eval_wr_history[0]
                delta_eval_score = eval_score - eval_score_history[0]
            eval_wr_history.append(win_rate)
            eval_score_history.append(eval_score)

            avg_train_25 = float(np.mean(episode_rewards[-25:]))
            is_pulse_active = bool(status == "PULSE")

            curr_params = torch.cat([p.detach().flatten().cpu() for p in learner.eval_rnn.parameters()])
            param_delta = float(torch.norm(curr_params - prev_params).item())
            prev_params = curr_params
            avg_loss = float(np.mean(recent_losses)) if recent_losses else -1.0
            recent_losses.clear()

            top_a = int(np.argmax(probe.latest_L))
            current_max_L = float(probe.latest_L[top_a])
            sorted_L = np.sort(probe.latest_L)
            l_margin = float(sorted_L[-1] - sorted_L[-2]) if len(sorted_L) > 1 else current_max_L
            top_alive = float(probe.last_alive_rate[top_a])
            top_spread = float(probe.last_mean_spread[top_a])
            top_h = float(probe.last_h[top_a])
            top_L_cond = float(probe.last_L_cond[top_a])

            payload = {
                "episode": episode,
                "total_episodes": total_episodes,
                "status": status,
                "status_tag": status_tag,
                "avg_train": avg_train_25,
                "eval_score": eval_score,
                "win_rate": win_rate,
                "delta_win_rate": delta_win_rate,
                "delta_eval_score": delta_eval_score,
                "epsilon": float(np.max(eps_vec)),
                "is_pulse": is_pulse_active,
                "max_L": current_max_L,
                "lazy_agent": top_a,
                "L_cond": top_L_cond,
                "L_margin": l_margin,
                "top_alive_rate": top_alive,
                "top_mean_spread": top_spread,
                "top_entropy": top_h,
                "alert_streak": int(probe.alert_streak),
                "ceiling_blocks": int(probe.ceiling_block_count),
                "discovery_dismissals": int(probe.discovery_dismiss_count),
                "last_decision": probe.last_decision,
                "last_reason": probe.last_reason,
                "eval_ep_len": eval_stats["ep_len"],
                "eval_allies_alive": eval_stats["allies_alive"],
                "eval_q_mean": eval_stats["q_mean"],
                "eval_q_spread": eval_stats["q_spread"],
                "flip_anc": eval_stats["flip_anc"],
                "flip_pert": eval_stats["flip_pert"],
                "param_delta": param_delta,
                "train_loss": avg_loss,
            }
            _collect_safe(collector, collect_accepts_kwargs, collect_allowed_params, payload)

            loss_str = f" loss:{avg_loss:.4f}" if avg_loss >= 0.0 else ""
            ckpt_diag_line = (
                f"    -> A{top_a}[alive:{top_alive:.2f} spr:{top_spread:.2f} H:{top_h:.2f} "
                f"Lc:{top_L_cond:.3f} dL:{l_margin:.3f} strk:{probe.alert_streak} "
                f"blk:{probe.ceiling_block_count} dsm:{probe.discovery_dismiss_count}] | "
                f"Gate[{probe.last_decision}:{probe.last_reason} dWR:{delta_win_rate:+.2f} dSc:{delta_eval_score:+.2f}] | "
                f"Eval[alive:{eval_stats['allies_alive']:.2f} len:{eval_stats['ep_len']:.1f} "
                f"Q:{eval_stats['q_mean']:.2f} Qspr:{eval_stats['q_spread']:.2f}] | "
                f"Flip[anc:{eval_stats['flip_anc'] * 100:4.1f}% pert:{eval_stats['flip_pert'] * 100:4.1f}%] | "
                f"dW:{param_delta:.3f}{loss_str}"
            )

        # 6. Console progress stream
        avg_train = float(np.mean(episode_rewards[-25:])) if episode_rewards else 0.0
        disp_eps = float(np.max(eps_vec))

        if probe.filled_size >= probe.window_size:
            l_max_disp = f"{np.max(probe.latest_L):.3f}(A{np.argmax(probe.latest_L)})"
        else:
            l_max_disp = f"{probe.filled_size}/{probe.window_size}"

        print(
            f"\rEp {episode + 1:04d}/{total_episodes} [{status_tag:9s}] | "
            f"L_i: {l_max_disp:>9s} | "
            f"Train: {avg_train:5.2f} | Eval Reward: {eval_score:5.2f} | "
            f"Win Rate: {win_rate * 100:5.1f}% | Epsilon: {disp_eps:.3f}",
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


if __name__ == "__main__":
    mode = "anp_full_auto"  # "vanilla" or "anp_full_auto"
    map_name = "2s3z"
    seed = 11
    total_episodes = 4500
    explore_stop = 1360

    auto_threshold = 0.10
    auto_borderline = 1400
    auto_pulse_duration = 200
    pulse_max_count = 3
    min_pulse_gap = 800
    phi = 1.8

    persist_episodes = 20
    discovery_wr_delta = 0.05
    discovery_score_delta = 0.5

    run_experiment(
        mode=mode,
        map_name=map_name,
        seed=seed,
        total_episodes=total_episodes,
        explore_stop=explore_stop,
        auto_threshold=auto_threshold,
        auto_borderline=auto_borderline,
        auto_pulse_duration=auto_pulse_duration,
        pulse_max_count=pulse_max_count,
        min_pulse_gap=min_pulse_gap,
        phi=phi,
        persist_episodes=persist_episodes,
        discovery_wr_delta=discovery_wr_delta,
        discovery_score_delta=discovery_score_delta,
    )