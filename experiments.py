"""Runs a grid of (variant x seed) training runs in parallel worker processes.

Each run writes to <out>/<variant>/seed_<seed>/ (see trainer.train), and its
stdout goes to stdout.log in that directory. Runs whose summary.json already
exists are skipped, so an interrupted sweep can simply be restarted.

    .venv/bin/python experiments.py --out runs/main --total-steps 200000 \
        --seeds 1 2 3 --workers 4

plot_results.py then turns <out> into figures and tables.
"""

import argparse
import contextlib
import multiprocessing as mp
import os
import time

from factory import VARIANTS, make_variant_config

DEFAULT_VARIANTS = [
    "random", "dqn", "double_dqn", "dueling_dqn", "per_dqn", "combined_dqn", "ppo",
]


def _run_one(job):
    variant, seed, out, overrides = job
    run_dir = os.path.join(out, variant, f"seed_{seed}")
    os.makedirs(run_dir, exist_ok=True)
    algo, cfg = make_variant_config(
        variant, seed=seed, run_dir=run_dir, torch_threads=1, **overrides
    )
    # imported here so the parent process doesn't initialise torch/ALE
    from trainer import train

    t0 = time.time()
    with open(os.path.join(run_dir, "stdout.log"), "w") as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        train(algo, cfg, variant=variant)
    return variant, seed, time.time() - t0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="runs/main")
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS,
                        choices=sorted(VARIANTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--total-steps", type=int, default=200_000)
    parser.add_argument("--eval-every", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--checkpoint-every", type=int, default=50_000)
    parser.add_argument("--workers", type=int, default=max(os.cpu_count() or 1, 1))
    args = parser.parse_args()

    overrides = {
        "total_steps": args.total_steps,
        "eval_every": args.eval_every,
        "eval_episodes": args.eval_episodes,
        "checkpoint_every": args.checkpoint_every,
    }
    jobs = []
    # seed-major order, so a partially finished sweep has every variant on
    # the first seeds rather than all seeds of the first variants
    for seed in args.seeds:
        for variant in args.variants:
            if os.path.exists(os.path.join(args.out, variant, f"seed_{seed}", "summary.json")):
                print(f"skip {variant} seed={seed} (already finished)", flush=True)
                continue
            jobs.append((variant, seed, args.out, overrides))

    print(f"{len(jobs)} runs on {args.workers} workers -> {args.out}", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
        for variant, seed, secs in pool.imap_unordered(_run_one, jobs):
            print(f"finished {variant} seed={seed} in {secs / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
