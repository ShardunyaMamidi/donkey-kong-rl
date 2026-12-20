import os
import random
import time
from dataclasses import asdict

import numpy as np
import torch

from envs import make_env
from factory import make_agent, make_variant_config
from run_logger import RunLogger


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# Runs eval_episodes episodes with the agent's evaluation policy
# (agent.act(obs, explore=False)) on a separate env. Episode k always starts
# from reset(seed=seed + k), so every evaluation round of a run - and the
# same seed across algorithms - faces the same set of starting conditions.
def evaluate(agent, env, episodes, max_steps, seed):
    results = []
    for k in range(episodes):
        state, info = env.reset(seed=seed + k)
        raw_return = clipped_return = 0.0
        length = 0
        done = False
        while not done and length < max_steps:
            action = agent.act(state, explore=False)
            state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            clipped_return += reward
            raw_return += info["raw_reward"]
            length += 1
        results.append((raw_return, clipped_return, length))
    return np.array(results, dtype=np.float64)


# algorithm-agnostic training loop: env stepping, episode bookkeeping, logging,
# evaluation and checkpointing live here; everything algorithm-specific goes
# through the BaseAgent hooks (act / observe / update).
#
# Writes into cfg.run_dir:
#   config.json      algo, variant and the full config
#   train.csv        one row per training episode
#   eval.csv         one row per evaluation round (+ eval_episodes.csv per episode)
#   summary.json     totals and wall-clock timing at the end of the run
#   checkpoints/     {algo}_step_{n}.pt every checkpoint_every steps + {algo}_final.pt
def train(algo, cfg, variant=None, verbose=True):
    variant = variant or algo
    if cfg.torch_threads:
        torch.set_num_threads(cfg.torch_threads)
    seed_everything(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_dir = os.path.join(cfg.run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    logger = RunLogger(cfg.run_dir)
    logger.write_json("config", {"algo": algo, "variant": variant, "config": asdict(cfg)})

    env = make_env(cfg)
    eval_env = make_env(cfg)
    env.action_space.seed(cfg.seed)
    eval_env.action_space.seed(cfg.seed + 10_000)
    eval_seed = cfg.seed + 10_000
    agent = make_agent(algo, cfg, env, device)

    start = time.time()

    def save(tag):
        path = os.path.join(ckpt_dir, f"{algo}_{tag}.pt")
        torch.save(agent.checkpoint(), path)
        return path

    def run_eval(step):
        t0 = time.time()
        results = evaluate(agent, eval_env, cfg.eval_episodes, cfg.eval_max_steps, eval_seed)
        for k, (raw, clipped, length) in enumerate(results):
            logger.log("eval_episodes", {
                "step": step, "episode": k, "return_raw": raw,
                "return_clipped": clipped, "length": int(length),
            })
        row = {
            "step": step,
            "return_raw_mean": results[:, 0].mean(),
            "return_raw_std": results[:, 0].std(),
            "return_raw_min": results[:, 0].min(),
            "return_raw_max": results[:, 0].max(),
            "return_clipped_mean": results[:, 1].mean(),
            "length_mean": results[:, 2].mean(),
            "wall_time": time.time() - start,
            "eval_time": time.time() - t0,
        }
        logger.log("eval", row)
        if verbose:
            print(f"[{variant} seed={cfg.seed}] eval @ {step}: "
                  f"score={row['return_raw_mean']:.1f} +- {row['return_raw_std']:.1f}, "
                  f"len={row['length_mean']:.0f}", flush=True)
        return row

    run_eval(0)

    state, info = env.reset(seed=cfg.seed)
    episode = 0
    ep_raw = ep_clipped = 0.0
    ep_len = 0
    eval_time = 0.0
    last_eval = None
    step = 0
    for step in range(1, cfg.total_steps + 1):
        action = agent.act(state)
        next_state, reward, terminated, truncated, info = env.step(action)

        agent.observe(state, action, reward, next_state, terminated, truncated)
        agent.update()

        state = next_state
        ep_raw += info["raw_reward"]
        ep_clipped += reward
        ep_len += 1

        if terminated or truncated:
            row = {
                "step": step, "episode": episode, "return_raw": ep_raw,
                "return_clipped": ep_clipped, "length": ep_len,
                "terminated": int(terminated), "wall_time": time.time() - start,
            }
            row.update(agent.log_stats())
            logger.log("train", row)
            if verbose and episode % 20 == 0:
                extras = ", ".join(
                    f"{k}={v:.3g}" for k, v in row.items()
                    if k not in ("step", "episode", "return_raw", "return_clipped",
                                 "length", "terminated", "wall_time")
                )
                sps = step / (time.time() - start)
                print(f"[{variant} seed={cfg.seed}] ep {episode} step {step}: "
                      f"score={ep_raw:.0f} len={ep_len} {extras} ({sps:.0f} steps/s)",
                      flush=True)
            episode += 1
            ep_raw = ep_clipped = 0.0
            ep_len = 0
            state, info = env.reset()
            if cfg.total_episodes is not None and episode >= cfg.total_episodes:
                break

        if step % cfg.eval_every == 0:
            last_eval = run_eval(step)
            eval_time += last_eval["eval_time"]
        if step % cfg.checkpoint_every == 0:
            save(f"step_{step}")

    if last_eval is None or last_eval["step"] != step:
        last_eval = run_eval(step)
        eval_time += last_eval["eval_time"]
    final_path = save("final")

    total_time = time.time() - start
    logger.write_json("summary", {
        "algo": algo,
        "variant": variant,
        "seed": cfg.seed,
        "total_steps": step,
        "total_frames": step * cfg.frame_skip,
        "episodes": episode,
        "wall_time_s": total_time,
        "eval_time_s": eval_time,
        "train_steps_per_s": step / max(total_time - eval_time, 1e-9),
        "num_parameters": agent.num_parameters(),
        "device": str(device),
        "final_eval_return_raw_mean": last_eval["return_raw_mean"],
        "final_checkpoint": final_path,
    })
    logger.close()
    env.close()
    eval_env.close()
    if verbose:
        print(f"[{variant} seed={cfg.seed}] done in {total_time / 60:.1f} min, "
              f"final checkpoint: {final_path}", flush=True)
    return agent


if __name__ == "__main__":
    # tiny values so this runs quickly as a smoke test of every variant; use
    # main.py / experiments.py for real runs
    from factory import VARIANTS

    for name in ["dqn", "combined_dqn", "ppo", "random"]:
        algo = VARIANTS[name][0]
        extra = {}
        if algo == "dqn":
            extra = {"warmup_steps": 100, "buffer_capacity": 500, "epsilon_decay_steps": 300}
        elif algo == "ppo":
            extra = {"rollout_steps": 128, "minibatch_size": 32}
        _, smoke_cfg = make_variant_config(
            name,
            total_steps=600,
            eval_every=300,
            eval_episodes=1,
            eval_max_steps=100,
            checkpoint_every=300,
            run_dir=f"runs/smoke/{name}",
            **extra,
        )
        train(algo, smoke_cfg, variant=name)
