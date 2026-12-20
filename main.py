import argparse
import ast
import os

from factory import VARIANTS, make_variant_config
from trainer import train


# "key=value" -> (key, python literal), e.g. learning_rate=3e-4, double=True
def parse_override(text):
    key, _, value = text.partition("=")
    try:
        return key, ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return key, value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="One real (possibly long) training run. For multi-seed "
                    "comparisons use experiments.py."
    )
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="dqn",
                        help="algorithm preset, e.g. dqn, double_dqn, combined_dqn, ppo")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--run-dir", default=None,
                        help="default: runs/<variant>/seed_<seed>")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="override any config field, e.g. --set learning_rate=3e-4")
    args = parser.parse_args()

    overrides = dict(parse_override(item) for item in args.set)
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.total_steps is not None:
        overrides["total_steps"] = args.total_steps
    algo, cfg = make_variant_config(args.variant, **overrides)
    run_dir = args.run_dir or os.path.join("runs", args.variant, f"seed_{cfg.seed}")
    algo, cfg = make_variant_config(args.variant, **overrides, run_dir=run_dir)

    # real training run using the config's default hyperparameters + overrides
    train(algo, cfg, variant=args.variant)
