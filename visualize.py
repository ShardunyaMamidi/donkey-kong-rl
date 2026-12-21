"""Qualitative figures for the report.

  preprocessing   raw frame -> grayscale -> 84x84 -> 4-frame stack
  rollout         play one evaluation episode from a checkpoint; save an
                  .mp4 and a strip of evenly spaced frames
  actions         action-frequency heatmap of each variant's final policy

    .venv/bin/python visualize.py preprocessing --out results/figures
    .venv/bin/python visualize.py rollout --checkpoint runs/main/dqn/seed_1/checkpoints/dqn_final.pt
    .venv/bin/python visualize.py actions --runs runs/main --out results/figures
"""

import argparse
import glob
import os

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from envs import make_env  # noqa: E402
from factory import config_from_dict, make_agent, make_config  # noqa: E402

TEXT_2 = "#666666"


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"wrote {os.path.join(out, name)}.png")


def preprocessing(out, seed=0, warmup=60):
    cfg = make_config("random", seed=seed)
    env = make_env(cfg, render_mode="rgb_array")
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    # move a little so the frame stack shows motion
    for _ in range(warmup):
        obs, *_ = env.step(env.action_space.sample())
    rgb = env.render()
    gray = env.unwrapped.ale.getScreenGrayscale()
    env.close()

    fig, axes = plt.subplots(1, 6, figsize=(7.6, 2.0),
                             gridspec_kw={"width_ratios": [1.0, 1.0, 0.84, 0.84, 0.84, 0.84]})
    panels = [
        (rgb, None, f"(a) raw RGB\n{rgb.shape[0]}×{rgb.shape[1]}×3"),
        (gray, "gray", f"(b) grayscale\n{gray.shape[0]}×{gray.shape[1]}"),
    ] + [(obs[k], "gray", f"(c) stack t{k - 3:+d}\n84×84" if k < 3 else "(c) stack t\n84×84")
         for k in range(4)]
    for ax, (img, cmap, title) in zip(axes, panels):
        ax.imshow(img, cmap=cmap, vmin=0, vmax=255)
        ax.set_title(title, fontsize=7)
        ax.axis("off")
    _save(fig, out, "preprocessing")


def _load(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    cfg = config_from_dict(checkpoint["algo"], checkpoint["config"])
    return checkpoint, cfg


def rollout(checkpoint_path, out, seed=10_000, max_steps=5_000, strip=6):
    device = torch.device("cpu")
    checkpoint, cfg = _load(checkpoint_path, device)
    env = make_env(cfg, render_mode="rgb_array")
    agent = make_agent(checkpoint["algo"], cfg, env, device)
    agent.load_checkpoint(checkpoint)

    state, _ = env.reset(seed=seed)
    frames = [env.render()]
    score, done, steps = 0.0, False, 0
    while not done and steps < max_steps:
        state, reward, terminated, truncated, info = env.step(agent.act(state, explore=False))
        score += info["raw_reward"]
        done = terminated or truncated
        frames.append(env.render())
        steps += 1
    env.close()

    os.makedirs(out, exist_ok=True)
    name = os.path.splitext(os.path.basename(checkpoint_path))[0]
    seed_dir = os.path.dirname(os.path.dirname(checkpoint_path))
    run = (os.path.basename(os.path.dirname(seed_dir)) + "_" + os.path.basename(seed_dir))
    stem = os.path.join(out, f"{run}_{name}")
    h, w, _ = frames[0].shape
    # 60 fps game, one rendered frame per agent step (4 frames) -> 15 fps
    writer = cv2.VideoWriter(stem + ".mp4", cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
    for f in frames:
        writer.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    writer.release()

    picks = np.linspace(0, len(frames) - 1, strip).astype(int)
    fig, axes = plt.subplots(1, strip, figsize=(1.25 * strip, 2.1))
    for ax, i in zip(axes, picks):
        ax.imshow(frames[i])
        ax.set_title(f"step {i}", fontsize=7)
        ax.axis("off")
    fig.suptitle(f"{run}: score {score:.0f}, {steps} steps",
                 fontsize=8, color=TEXT_2, y=0.98)
    fig.savefig(stem + "_strip.png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"{stem}.mp4: score={score:.0f} steps={steps}")
    return score, steps


def actions(runs_root, out, episodes=3, max_steps=3_000):
    from plot_results import LABELS, ORDER

    device = torch.device("cpu")
    names, freqs, meanings = [], [], None
    for variant in ["random"] + ORDER:
        paths = sorted(glob.glob(os.path.join(runs_root, variant, "seed_*", "checkpoints",
                                              "*_final.pt")))
        if not paths:
            continue
        counts = None
        for path in paths:
            checkpoint, cfg = _load(path, device)
            env = make_env(cfg)
            env.action_space.seed(cfg.seed)
            agent = make_agent(checkpoint["algo"], cfg, env, device)
            agent.load_checkpoint(checkpoint)
            meanings = env.unwrapped.get_action_meanings()
            counts = np.zeros(env.action_space.n) if counts is None else counts
            for k in range(episodes):
                state, _ = env.reset(seed=20_000 + k)
                done, steps = False, 0
                while not done and steps < max_steps:
                    a = agent.act(state, explore=False)
                    counts[a] += 1
                    state, _, terminated, truncated, _ = env.step(a)
                    done = terminated or truncated
                    steps += 1
            env.close()
        names.append(LABELS[variant])
        freqs.append(counts / counts.sum())
        print(f"{variant}: top actions", [meanings[i] for i in np.argsort(-counts)[:3]])

    freqs = np.array(freqs)
    fig, ax = plt.subplots(figsize=(7.4, 0.45 * len(names) + 1.3))
    im = ax.imshow(freqs, cmap="Blues", vmin=0, aspect="auto")
    ax.set_xticks(range(len(meanings)), meanings, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=8)
    ax.grid(False)
    for i in range(freqs.shape[0]):
        for j in range(freqs.shape[1]):
            if freqs[i, j] >= 0.1:
                ax.text(j, i, f"{freqs[i, j]:.0%}", ha="center", va="center", fontsize=6,
                        color="white" if freqs[i, j] > 0.35 else "#191919")
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cbar.set_label("share of actions", fontsize=8)
    ax.set_title("Action distribution of final evaluation policies (all seeds pooled)",
                 fontsize=9, loc="left")
    _save(fig, out, "action_distribution")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preprocessing")
    p.add_argument("--out", default="results/figures")
    p = sub.add_parser("rollout")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", default="results/rollouts")
    p.add_argument("--seed", type=int, default=10_000)
    p = sub.add_parser("actions")
    p.add_argument("--runs", default="runs/main")
    p.add_argument("--out", default="results/figures")
    args = parser.parse_args()

    if args.cmd == "preprocessing":
        preprocessing(args.out)
    elif args.cmd == "rollout":
        rollout(args.checkpoint, args.out, seed=args.seed)
    else:
        actions(args.runs, args.out)
