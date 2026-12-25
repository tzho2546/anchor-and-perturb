import copy
import inspect
import random
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from anp_main import SMACWrapper, VectorEpsilonQMIXLearner, _collect_safe
from json_collector_poc import JSONCollector
from qmix import BaseMultiAgentEnv, EpisodeReplayBuffer


class AgnosticQProbe:
    """Env-agnostic laziness probe using only executed actions and Q-values."""

    def __init__(
        self,
        n_agents: int,
        n_actions: int,
        window_size: int = 1000,
        beta: float = 1.0,
    ):
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.window_size = window_size
        self.beta = beta

        self.action_history = np.zeros((n_agents, window_size), dtype=np.int64)
        self.spread_history = np.zeros((n_agents, window_size), dtype=np.float32)

        self.global_ptr = 0
        self.filled_size = 0

        self.latest_L = np.zeros(n_agents, dtype=np.float32)
        self.last_mean_spread = np.zeros(n_agents, dtype=np.float32)
        self.last_h = np.zeros(n_agents, dtype=np.float32)

    def update_step(self, actions: List[int], q_vals: np.ndarray):
        idx = self.global_ptr % self.window_size
        for i in range(self.n_agents):
            self.action_history[i, idx] = actions[i]
            q_i = q_vals[i]
            self.spread_history[i, idx] = float(np.max(q_i) - np.mean(q_i))

        self.global_ptr += 1
        if self.filled_size < self.window_size:
            self.filled_size += 1

    def compute_L(self) -> np.ndarray:
        if self.filled_size < self.window_size:
            return self.latest_L

        h_i = np.zeros(self.n_agents, dtype=np.float32)
        for i in range(self.n_agents):
            self.last_mean_spread[i] = float(np.mean(self.spread_history[i, :self.filled_size]))
            counts = np.bincount(self.action_history[i, :self.filled_size], minlength=self.n_actions)
            probs = counts / float(self.filled_size)
            probs = probs[probs > 0]
            h_i[i] = float(-np.sum(probs * np.log(probs)))

        self.last_h = h_i.copy()
        max_ms = float(np.max(self.last_mean_spread))
        self.latest_L = (1.0 - (self.last_mean_spread / (max_ms + 1e-5))) * np.exp(-self.beta * h_i)
        return self.latest_L


class ReturnCrashAnchorDetector:
    """Scale-invariant R-only state machine for ---|__|--|_ (end):
    1. Tracks peak eval return R and caches the pre-crash eval_rnn snapshot.
    2. Crash #1 (drop_ratio from peak): freezes cached peak RNN as anchor, waits for recovery.
    3. Crash #2 (drop_ratio from recovered peak): schedules stop after stop_delay episodes.
    """

    def __init__(
        self,
        start_ep: int = 1360,
        drop_ratio: float = 0.25,     # 25% drop from rolling peak R counts as a crash
        recover_ratio: float = 0.85,  # Must recover to 85% of Crash #1 peak before re-arming
        min_peak_r: float = 1e-3,     # Avoid triggering on near-zero returns
        stop_delay: int = 350,        # ~300-400 ep tail after Crash #2
    ):
        self.start_ep = start_ep
        self.drop_ratio = drop_ratio
        self.recover_ratio = recover_ratio
        self.min_peak_r = min_peak_r
        self.stop_delay = stop_delay

        self.armed = False
        self.peak_r = -float("inf")
        self.peak_ep = -1
        self.crash1_peak_r = 0.0
        self.peak_rnn: Optional[torch.nn.Module] = None

        self.anchor_rnn: Optional[torch.nn.Module] = None
        self.anchor_ep: Optional[int] = None

        self.crash_count = 0
        self.crash_eps: List[int] = []
        self.stop_at_ep: Optional[int] = None

    def update(self, episode: int, eval_r: float, eval_rnn: torch.nn.Module, device) -> bool:
        if episode < self.start_ep:
            return False

        if self.stop_at_ep is not None:
            return episode >= self.stop_at_ep

        if not self.armed:
            if (self.crash_count == 0 and eval_r > self.min_peak_r) or (
                self.crash_count == 1 and eval_r >= self.crash1_peak_r * self.recover_ratio
            ):
                self.armed = True
                self.peak_r = eval_r
                self.peak_ep = episode
                if self.crash_count == 0:
                    self.peak_rnn = copy.deepcopy(eval_rnn).to(device)
                    self.peak_rnn.eval()
            return False

        if eval_r >= self.peak_r:
            self.peak_r = eval_r
            self.peak_ep = episode
            if self.crash_count == 0:
                self.peak_rnn = copy.deepcopy(eval_rnn).to(device)
                self.peak_rnn.eval()
            return False

        rel_drop = (self.peak_r - eval_r) / max(abs(self.peak_r), 1e-6)
        if rel_drop >= self.drop_ratio:
            self.crash_count += 1
            self.crash_eps.append(episode)
            self.armed = False
            print(
                f"\n>>> [CRASH #{self.crash_count}] Ep {episode + 1}: "
                f"R={eval_r:.2f} (peak {self.peak_r:.2f} at Ep {self.peak_ep + 1}, -{rel_drop * 100:.1f}%)"
            )

            if self.crash_count == 1:
                self.crash1_peak_r = self.peak_r
                self.anchor_rnn = self.peak_rnn
                self.anchor_ep = self.peak_ep
                print(
                    f">>> [ANCHOR CAUGHT] Froze pre-crash RNN from Ep {self.anchor_ep + 1} "
                    f"(R={self.peak_r:.2f})"
                )
            elif self.crash_count >= 2:
                self.stop_at_ep = episode + self.stop_delay
                print(
                    f">>> [STOP SCHEDULED] Ending run at Ep {self.stop_at_ep + 1} "
                    f"(+{self.stop_delay} ep delay)"
                )

            self.peak_r = eval_r

        return False


def evaluate_greedy_agnostic(
    env: BaseMultiAgentEnv,
    learner: VectorEpsilonQMIXLearner,
    env_info: Dict[str, Any],
    num_episodes: int = 20,
    anchor_rnn: Optional[torch.nn.Module] = None,
    anchor_target: Optional[int] = None,
) -> Dict[str, float]:
    n_agents = env_info["n_agents"]
    target_rnn = getattr(learner, "target_rnn", None)

    eval_rewards, eval_lens = [], []
    q_means, q_spreads, target_q_gaps = [], [], []
    anc_flips, anc_steps = 0, 0
    pert_flips, pert_steps = 0, 0

    for _ in range(num_episodes):
        obs, _ = env.reset()
        hidden = learner.eval_rnn.init_hidden(n_agents).to(learner.device)
        anc_hidden = anchor_rnn.init_hidden(n_agents).to(learner.device) if anchor_rnn is not None else None
        tgt_hidden = target_rnn.init_hidden(n_agents).to(learner.device) if target_rnn is not None else None

        ep_reward = 0.0
        steps = 0

        for _ in range(env_info["episode_limit"]):
            avail = [env.get_avail_agent_actions(i) for i in range(n_agents)]
            actions, hidden, q_vals = learner.select_action(obs, hidden, avail, epsilon=0.0)

            obs_t = None
            inputs = None
            if anchor_rnn is not None or target_rnn is not None:
                obs_t = torch.FloatTensor(np.array(obs)).unsqueeze(0).to(learner.device)
                inputs = learner._build_inputs(obs_t, 1).view(n_agents, -1)

            anc_actions = None
            if anchor_rnn is not None:
                with torch.no_grad():
                    anc_q, anc_hidden = anchor_rnn(inputs, anc_hidden)
                    anc_q = anc_q.cpu().numpy()
                anc_actions = [
                    int(np.argmax(np.where(np.asarray(avail[i]) == 1, anc_q[i], -1e9)))
                    for i in range(n_agents)
                ]

            tgt_q = None
            if target_rnn is not None:
                with torch.no_grad():
                    tq, tgt_hidden = target_rnn(inputs, tgt_hidden)
                    tgt_q = tq.cpu().numpy()

            for i in range(n_agents):
                q_i = q_vals[i]
                q_max = float(np.max(q_i))
                q_means.append(q_max)
                q_spreads.append(float(q_max - np.mean(q_i)))

                if tgt_q is not None:
                    target_q_gaps.append(float(q_max - np.max(tgt_q[i])))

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

    return {
        "eval_score": float(np.mean(eval_rewards)),
        "eval_score_std": float(np.std(eval_rewards)),
        "ep_len": float(np.mean(eval_lens)),
        "q_mean": float(np.mean(q_means)) if q_means else 0.0,
        "q_spread": float(np.mean(q_spreads)) if q_spreads else 0.0,
        "target_q_gap": float(np.mean(target_q_gaps)) if target_q_gaps else 0.0,
        "flip_anc": (anc_flips / anc_steps) if anc_steps > 0 else 0.0,
        "flip_pert": (pert_flips / pert_steps) if pert_steps > 0 else 0.0,
    }


def _flat_params(module: Optional[torch.nn.Module]) -> Optional[torch.Tensor]:
    if module is None:
        return None
    params = [p.detach().flatten().cpu() for p in module.parameters()]
    return torch.cat(params) if params else None


def run_vanilla_agnostic_poc(
    env: BaseMultiAgentEnv,
    seed: int,
    run_label: str = "env",
    total_episodes: int = 4500,
    explore_stop: int = 1360,
    drop_ratio: float = 0.25,
    recover_ratio: float = 0.85,
    stop_delay: int = 350,
    save_anchor_ckpt: bool = True,
):
    env_info = env.get_env_info()
    tag = f"qmix_vanilla_agnostic_seed{seed}_{run_label}"
    collector = JSONCollector(tag)
    collect_sig = inspect.signature(collector.collect)
    collect_accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in collect_sig.parameters.values()
    )
    collect_allowed_params = set(collect_sig.parameters.keys())

    probe = AgnosticQProbe(
        n_agents=env_info["n_agents"],
        n_actions=env_info["n_actions"],
        window_size=1000,
        beta=1.0,
    )
    detector = ReturnCrashAnchorDetector(
        start_ep=explore_stop,
        drop_ratio=drop_ratio,
        recover_ratio=recover_ratio,
        stop_delay=stop_delay,
    )

    learner = VectorEpsilonQMIXLearner(env_info=env_info, lr=0.001, target_update_interval=200)
    buffer = EpisodeReplayBuffer(
        capacity=2500,
        episode_limit=env_info["episode_limit"],
        n_agents=env_info["n_agents"],
        obs_dim=env_info["obs_dim"],
        state_dim=env_info["state_dim"],
        n_actions=env_info["n_actions"],
    )

    mixer_module = getattr(learner, "eval_mixer", None) or getattr(learner, "mixer", None)
    prev_rnn_params = _flat_params(learner.eval_rnn)
    prev_mixer_params = _flat_params(mixer_module)

    print("\n" + "#" * 70)
    print(f"AGNOSTIC VANILLA POC | Label={run_label} | Seed={seed} | Horizon={total_episodes}")
    print(f"R Detector -> start={explore_stop}, drop={drop_ratio * 100:.0f}%, recover={recover_ratio * 100:.0f}%, delay={stop_delay}")
    print("#" * 70 + "\n")

    recent_losses: List[float] = []
    episode_rewards: List[float] = []
    loss_ema: Optional[float] = None
    prev_q_mean: Optional[float] = None
    eval_score = 0.0
    anchor_target: Optional[int] = None
    anchor_saved = False

    for episode in range(total_episodes):
        eps = max(0.05, 1.0 - (0.95 * (episode / explore_stop))) if episode < explore_stop else 0.05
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
        total_reward = 0.0
        step = 0

        while step < env_info["episode_limit"]:
            avail = [env.get_avail_agent_actions(i) for i in range(env_info["n_agents"])]
            ep_data["obs"][step] = np.array(obs)
            ep_data["states"][step] = np.array(state)
            ep_data["avail_actions"][step] = np.array(avail)

            actions, hidden, q_vals = learner.select_action(obs, hidden, avail, epsilon=eps_vec)
            probe.update_step(actions, q_vals)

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
            loss_out = learner.train_step(buffer.sample(32))
            if isinstance(loss_out, (int, float, np.floating)):
                recent_losses.append(float(loss_out))
            elif torch.is_tensor(loss_out):
                recent_losses.append(float(loss_out.detach().item()))

        probe.compute_L()

        ckpt_diag_line = None
        early_stop = False
        if (episode + 1) % 25 == 0:
            eval_stats = evaluate_greedy_agnostic(
                env,
                learner,
                env_info,
                num_episodes=20,
                anchor_rnn=detector.anchor_rnn,
                anchor_target=anchor_target,
            )
            eval_score = eval_stats["eval_score"]
            avg_train_25 = float(np.mean(episode_rewards[-25:]))
            std_train_25 = float(np.std(episode_rewards[-25:]))
            avg_train_100 = float(np.mean(episode_rewards[-100:]))
            r_slope = avg_train_25 - avg_train_100

            early_stop = detector.update(episode, eval_score, learner.eval_rnn, learner.device)

            if detector.anchor_rnn is not None and anchor_target is None:
                anchor_target = int(np.argmax(probe.latest_L))
                if save_anchor_ckpt and not anchor_saved:
                    ckpt_path = f"anchor_agnostic_{run_label}_seed{seed}_ep{detector.anchor_ep + 1}.pt"
                    torch.save(detector.anchor_rnn.state_dict(), ckpt_path)
                    print(f">>> [SAVED ANCHOR] {ckpt_path}")
                    anchor_saved = True

            # QMIX internal parameter velocities
            curr_rnn_params = _flat_params(learner.eval_rnn)
            param_delta = float(torch.norm(curr_rnn_params - prev_rnn_params).item())
            prev_rnn_params = curr_rnn_params

            curr_mixer_params = _flat_params(mixer_module)
            if curr_mixer_params is not None and prev_mixer_params is not None:
                mixer_param_delta = float(torch.norm(curr_mixer_params - prev_mixer_params).item())
                prev_mixer_params = curr_mixer_params
            else:
                mixer_param_delta = 0.0

            # TD loss & spike ratio
            avg_loss = float(np.mean(recent_losses)) if recent_losses else -1.0
            recent_losses.clear()
            if avg_loss >= 0.0:
                loss_ema = avg_loss if loss_ema is None else (0.9 * loss_ema + 0.1 * avg_loss)
                loss_ratio = avg_loss / max(loss_ema, 1e-6)
            else:
                loss_ratio = 1.0

            q_mean_delta = (eval_stats["q_mean"] - prev_q_mean) if prev_q_mean is not None else 0.0
            prev_q_mean = eval_stats["q_mean"]

            top_a = int(np.argmax(probe.latest_L))
            current_max_L = float(probe.latest_L[top_a])
            sorted_L = np.sort(probe.latest_L)
            l_margin = float(sorted_L[-1] - sorted_L[-2]) if len(sorted_L) > 1 else current_max_L

            payload: Dict[str, Any] = {
                "episode": episode,
                "total_episodes": total_episodes,
                "seed": seed,
                "status": "NOMINAL",
                "status_tag": f"CRASH{detector.crash_count}" if detector.crash_count > 0 else "NOMINAL",
                "epsilon": float(eps),
                # R telemetry
                "avg_train": avg_train_25,
                "train_std": std_train_25,
                "r_slope": r_slope,
                "eval_score": eval_score,
                "eval_score_std": eval_stats["eval_score_std"],
                "eval_ep_len": eval_stats["ep_len"],
                # Q telemetry
                "eval_q_mean": eval_stats["q_mean"],
                "q_mean_delta": q_mean_delta,
                "eval_q_spread": eval_stats["q_spread"],
                "max_L": current_max_L,
                "lazy_agent": top_a,
                "L_margin": l_margin,
                "top_mean_spread": float(probe.last_mean_spread[top_a]),
                "top_entropy": float(probe.last_h[top_a]),
                "flip_anc": eval_stats["flip_anc"],
                "flip_pert": eval_stats["flip_pert"],
                # QMIX internal telemetry
                "train_loss": avg_loss,
                "loss_ratio": loss_ratio,
                "param_delta": param_delta,
                "mixer_param_delta": mixer_param_delta,
                "target_q_gap": eval_stats["target_q_gap"],
                # Crash & anchor state
                "crash_count": detector.crash_count,
                "crash_armed": detector.armed,
                "crash_peak_r": detector.peak_r if detector.peak_r > -1e9 else 0.0,
                "anchor_ep": detector.anchor_ep if detector.anchor_ep is not None else -1,
                "stop_at_ep": detector.stop_at_ep if detector.stop_at_ep is not None else -1,
            }
            _collect_safe(collector, collect_accepts_kwargs, collect_allowed_params, payload)

            loss_str = f" loss:{avg_loss:.4f}({loss_ratio:.2f}x)" if avg_loss >= 0.0 else ""
            ckpt_diag_line = (
                f"    -> A{top_a}[spr:{probe.last_mean_spread[top_a]:.2f} H:{probe.last_h[top_a]:.2f} "
                f"dL:{l_margin:.3f}] | "
                f"R[ev:{eval_score:.2f}±{eval_stats['eval_score_std']:.2f} slp:{r_slope:+.2f} len:{eval_stats['ep_len']:.1f}] | "
                f"Q[m:{eval_stats['q_mean']:.2f}({q_mean_delta:+.2f}) spr:{eval_stats['q_spread']:.2f} gap:{eval_stats['target_q_gap']:+.2f}] | "
                f"Flip[anc:{eval_stats['flip_anc'] * 100:4.1f}% pert:{eval_stats['flip_pert'] * 100:4.1f}%] | "
                f"dW:{param_delta:.3f}/mix:{mixer_param_delta:.3f}{loss_str}"
            )

        avg_train = float(np.mean(episode_rewards[-25:]))
        l_disp = (
            f"{np.max(probe.latest_L):.3f}(A{np.argmax(probe.latest_L)})"
            if probe.filled_size >= probe.window_size
            else f"{probe.filled_size}/{probe.window_size}"
        )
        print(
            f"\rEp {episode + 1:04d}/{total_episodes} [C{detector.crash_count}] | "
            f"L_i: {l_disp:>9s} | Train R: {avg_train:5.2f} | "
            f"Eval R: {eval_score:5.2f} | Eps: {eps:.3f}",
            end="",
            flush=True,
        )

        if (episode + 1) % 25 == 0:
            print()
            if ckpt_diag_line is not None:
                print(ckpt_diag_line)
            if early_stop:
                print(
                    f"\n>>> [EARLY STOP] Seed={seed} | Anchor Ep={detector.anchor_ep + 1} | "
                    f"Crashes={[e + 1 for e in detector.crash_eps]} | Stopped Ep={episode + 1}"
                )
                break

    env.close()
    collector.close()


if __name__ == "__main__":
    seed = random.randint(0, 99)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Swap SMACWrapper for any BaseMultiAgentEnv without touching the runner above
    env = SMACWrapper(map_name="2s3z", seed=seed)
    run_vanilla_agnostic_poc(
        env=env,
        seed=seed,
        run_label="2s3z",
        total_episodes=4500,
        explore_stop=1360,
        drop_ratio=0.25,
        recover_ratio=0.85,
        stop_delay=350,
    )