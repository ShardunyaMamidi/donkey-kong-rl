"""Turns an experiments.py output directory into report figures and tables.

    .venv/bin/python plot_results.py --runs runs/main --out results

Reads <runs>/<variant>/seed_<n>/{train,eval,eval_episodes}.csv + summary.json
and writes into <out>/:
  figures/*.png and *.pdf   learning curves, final performance, diagnostics
  results_table.md / .tex   per-variant summary statistics and tests
  stats.json                the same numbers, machine-readable

Conventions: "score" is the raw (unclipped) Donkey Kong game score; agents
train on the clipped reward. x-axes are agent steps (1 step = 4 frames).
"Final score" of a run is the mean evaluation score over its last
--final-evals evaluation rounds. Shaded bands are +-1 standard deviation
across seeds.
"""

import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

# fixed variant -> colour mapping (validated categorical palette, slots 1-6 in
# order) so a variant keeps its colour in every figure; the random baseline is
# a neutral grey reference line, not a series colour
ORDER = ["dqn", "double_dqn", "dueling_dqn", "per_dqn", "combined_dqn", "ppo"]
COLORS = {
    "dqn": "#257de0",
    "double_dqn": "#f47230",
    "dueling_dqn": "#00b894",
    "per_dqn": "#f2a600",
    "combined_dqn": "#ee7fac",
    "ppo": "#008a17",
    "random": "#8a8a8a",
}
LABELS = {
    "random": "Random",
    "dqn": "DQN",
    "double_dqn": "Double DQN",
    "dueling_dqn": "Dueling DQN",
    "per_dqn": "PER DQN",
    "combined_dqn": "Double+Dueling+PER",
    "ppo": "PPO",
}
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": TEXT,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "lines.linewidth": 1.8,
    "text.color": TEXT,
})


# --------------------------------------------------------------------- loading
def load_runs(root):
    runs = {}
    for summary_path in sorted(glob.glob(os.path.join(root, "*", "seed_*", "summary.json"))):
        run_dir = os.path.dirname(summary_path)
        variant = os.path.basename(os.path.dirname(run_dir))
        with open(summary_path) as f:
            summary = json.load(f)
        run = {"summary": summary, "dir": run_dir, "seed": summary["seed"]}
        for name in ["train", "eval", "eval_episodes"]:
            path = os.path.join(run_dir, f"{name}.csv")
            run[name] = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
        runs.setdefault(variant, []).append(run)
    return runs


def present(runs, include_random=False):
    names = [v for v in ORDER if v in runs]
    return (["random"] if include_random and "random" in runs else []) + names


# ---------------------------------------------------------------- aggregation
def eval_matrix(variant_runs):
    """steps (common grid) x seeds matrix of mean evaluation scores."""
    steps = sorted(set.intersection(*[set(r["eval"]["step"]) for r in variant_runs]))
    mat = np.array([
        r["eval"].set_index("step").loc[steps, "return_raw_mean"].to_numpy()
        for r in variant_runs
    ]).T
    return np.array(steps), mat


def train_matrix(variant_runs, column, grid, window):
    """Rolling-mean of a per-episode training column, interpolated onto grid."""
    rows = []
    for r in variant_runs:
        df = r["train"]
        if df.empty or column not in df or df[column].notna().sum() < 2:
            continue
        d = df[["step", column]].dropna()
        smooth = d[column].rolling(window, min_periods=1).mean()
        vals = np.interp(grid, d["step"], smooth, left=np.nan, right=np.nan)
        rows.append(vals)
    return np.array(rows).T if rows else None


def final_scores(run, n_final):
    ev = run["eval"].sort_values("step")
    return float(ev["return_raw_mean"].iloc[-n_final:].mean())


def final_episodes(run, n_final):
    ev = run["eval_episodes"]
    last_steps = sorted(ev["step"].unique())[-n_final:]
    return ev[ev["step"].isin(last_steps)]["return_raw"].to_numpy()


def auc_score(run):
    """Mean evaluation score over the whole run (trapezoid area / duration):
    a sample-efficiency summary that rewards learning early."""
    ev = run["eval"].sort_values("step")
    x, y = ev["step"].to_numpy(), ev["return_raw_mean"].to_numpy()
    return float(np.trapezoid(y, x) / (x[-1] - x[0])) if len(x) > 1 else float(y[0])


# --------------------------------------------------------------------- figures
def _save(fig, out, name):
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, "figures", f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{name}.png")


def _kfmt(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))


def _random_line(ax, runs, n_final):
    if "random" in runs:
        level = np.mean([final_scores(r, n_final) for r in runs["random"]])
        ax.axhline(level, color=COLORS["random"], ls="--", lw=1.2, zorder=1)
        return level
    return None


def _band(ax, x, mat, color, label, lw=1.8):
    mean = np.nanmean(mat, axis=1)
    std = np.nanstd(mat, axis=1)
    ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.13, lw=0)
    ax.plot(x, mean, color=color, lw=lw, label=label)
    return mean


def fig_eval_curves(runs, out, n_final):
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for v in present(runs):
        steps, mat = eval_matrix(runs[v])
        _band(ax, steps, mat, COLORS[v], f"{LABELS[v]} (n={mat.shape[1]})")
    level = _random_line(ax, runs, n_final)
    if level is not None:
        ax.plot([], [], color=COLORS["random"], ls="--", lw=1.2, label="Random (final mean)")
    ax.set_xlabel("Agent steps (1 step = 4 frames)")
    ax.set_ylabel("Evaluation score (raw game points)")
    ax.set_title("Evaluation score during training (mean ± 1 SD across seeds)")
    _kfmt(ax)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper left", ncol=2)
    _save(fig, out, "eval_curves")


def fig_eval_small_multiples(runs, out, n_final):
    names = present(runs)
    cols = 3
    rows = int(np.ceil(len(names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(7.2, 2.3 * rows), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, v in zip(axes, names):
        steps, mat = eval_matrix(runs[v])
        for j in range(mat.shape[1]):
            ax.plot(steps, mat[:, j], color=COLORS[v], lw=0.9, alpha=0.45)
        ax.plot(steps, mat.mean(axis=1), color=COLORS[v], lw=2.0)
        _random_line(ax, runs, n_final)
        ax.set_title(LABELS[v], loc="left")
        _kfmt(ax)
    for ax in axes[len(names):]:
        ax.set_visible(False)
    for ax in axes[::cols]:
        ax.set_ylabel("Eval score")
    for ax in axes[-cols:]:
        ax.set_xlabel("Agent steps")
    fig.suptitle("Per-seed evaluation curves (thin: individual seeds, thick: mean, "
                 "dashed: random agent)", fontsize=9, color=TEXT_2, y=1.0)
    fig.tight_layout()
    _save(fig, out, "eval_small_multiples")


def fig_train_curves(runs, out, window, column="return_raw", name="train_curves",
                     ylabel="Training episode score (raw points)", title=None):
    total = max(r["summary"]["total_steps"] for rs in runs.values() for r in rs)
    grid = np.linspace(0, total, 200)
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    for v in present(runs, include_random=True):
        mat = train_matrix(runs[v], column, grid, window)
        if mat is None:
            continue
        if v == "random":
            ax.plot(grid, np.nanmean(mat, axis=1), color=COLORS[v], ls="--", lw=1.2,
                    label=LABELS[v])
        else:
            _band(ax, grid, mat, COLORS[v], LABELS[v])
    ax.set_xlabel("Agent steps (1 step = 4 frames)")
    ax.set_ylabel(ylabel)
    ax.set_title(title or f"Training episodes ({window}-episode rolling mean, ± 1 SD across seeds)")
    _kfmt(ax)
    ax.legend(loc="upper left", ncol=2)
    _save(fig, out, name)


def fig_final_performance(runs, out, n_final):
    names = present(runs, include_random=True)
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    rng = np.random.default_rng(0)
    for i, v in enumerate(names):
        scores = np.array([final_scores(r, n_final) for r in runs[v]])
        episodes = np.concatenate([final_episodes(r, n_final) for r in runs[v]])
        # pooled evaluation episodes: small grey dots (distribution)
        ax.scatter(i + rng.uniform(-0.28, 0.28, len(episodes)), episodes, s=9,
                   color="#c8c8c8", lw=0, zorder=2)
        # per-seed final scores: coloured dots with a surface ring
        ax.scatter(i + rng.uniform(-0.08, 0.08, len(scores)), scores, s=46,
                   color=COLORS[v], edgecolor="white", linewidth=1.5, zorder=4)
        ax.hlines(scores.mean(), i - 0.32, i + 0.32, color=TEXT, lw=2, zorder=5)
        ax.annotate(f"{scores.mean():.0f}", (i + 0.34, scores.mean()), va="center",
                    fontsize=8, color=TEXT)
    ax.set_xticks(range(len(names)), [LABELS[v] for v in names], rotation=20, ha="right", rotation_mode="anchor")
    ax.set_ylabel("Score (raw game points)")
    ax.set_title(f"Final performance: per-seed score (coloured, mean of last {n_final} evals), "
                 "seed mean (bar), pooled eval episodes (grey)", fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(bottom=0)
    _save(fig, out, "final_performance")


def fig_dqn_diagnostics(runs, out, window):
    dqn_names = [v for v in present(runs) if runs[v][0]["summary"]["algo"] == "dqn"]
    if not dqn_names:
        return
    total = max(r["summary"]["total_steps"] for v in dqn_names for r in runs[v])
    grid = np.linspace(0, total, 200)
    panels = [("loss", "Huber loss (IS-weighted for PER)"), ("q_mean", "Mean predicted Q(s,a)"),
              ("td_abs", "Mean |TD error|")]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.7))
    for ax, (col, title) in zip(axes, panels):
        for v in dqn_names:
            mat = train_matrix(runs[v], col, grid, window)
            if mat is not None:
                _band(ax, grid, mat, COLORS[v], LABELS[v], lw=1.5)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Agent steps")
        _kfmt(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    if labels:
        fig.legend(handles, labels, loc="lower center", ncol=len(labels), bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    _save(fig, out, "dqn_diagnostics")


def fig_ppo_diagnostics(runs, out):
    if "ppo" not in runs:
        return
    panels = [("entropy", "Policy entropy (nats)"), ("approx_kl", "Approx. KL per update"),
              ("clip_frac", "Clip fraction"), ("value_loss", "Value loss"),
              ("explained_variance", "Explained variance"), ("learning_rate", "Learning rate")]
    total = max(r["summary"]["total_steps"] for r in runs["ppo"])
    grid = np.linspace(0, total, 200)
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.4))
    for ax, (col, title) in zip(axes.ravel(), panels):
        mat = train_matrix(runs["ppo"], col, grid, 1)
        if mat is not None:
            for j in range(mat.shape[1]):
                ax.plot(grid, mat[:, j], color=COLORS["ppo"], lw=0.8, alpha=0.4)
            ax.plot(grid, np.nanmean(mat, axis=1), color=COLORS["ppo"], lw=1.8)
        if col == "entropy":
            ax.axhline(np.log(18), color=COLORS["random"], ls="--", lw=1)
            ax.annotate("uniform (ln 18)", (grid[-1], np.log(18)), ha="right", va="bottom",
                        fontsize=7, color=TEXT_2)
        ax.set_title(title, loc="left")
        _kfmt(ax)
    for ax in axes[-1]:
        ax.set_xlabel("Agent steps")
    fig.suptitle("PPO training diagnostics (thin: seeds, thick: mean)", fontsize=9,
                 color=TEXT_2, y=1.0)
    fig.tight_layout()
    _save(fig, out, "ppo_diagnostics")


def fig_schedules(runs, out):
    candidates = [v for v in ("dqn", "per_dqn", "combined_dqn", "ppo") if v in runs]
    if not candidates:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.4))
    specs = [("dqn", "epsilon", "DQN ε-greedy exploration rate"),
             ("per_dqn", "per_beta", "PER importance-sampling β"),
             ("ppo", "learning_rate", "PPO learning rate (annealed)")]
    for ax, (v, col, title) in zip(axes, specs):
        if v in runs and col in runs[v][0]["train"]:
            df = runs[v][0]["train"]
            ax.plot(df["step"], df[col], color=COLORS[v], lw=1.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Agent steps")
        _kfmt(ax)
    fig.tight_layout()
    _save(fig, out, "schedules")


def fig_throughput(runs, out):
    names = present(runs, include_random=True)
    sps = [np.mean([r["summary"]["train_steps_per_s"] for r in runs[v]]) for v in names]
    mins = [np.mean([r["summary"]["wall_time_s"] for r in runs[v]]) / 60 for v in names]
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
    y = np.arange(len(names))
    for ax, vals, title, fmt in [(axes[0], sps, "Training throughput (agent steps / s)", "{:.0f}"),
                                 (axes[1], mins, "Wall-clock time per run (min)", "{:.0f}")]:
        ax.barh(y, vals, height=0.55, color=[COLORS[v] for v in names])
        for yi, val in zip(y, vals):
            ax.annotate(fmt.format(val), (val, yi), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=8, color=TEXT)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
        ax.set_xscale("log")
    axes[0].set_yticks(y, [LABELS[v] for v in names])
    axes[0].invert_yaxis()
    fig.text(0.5, -0.04, "CPU only, 1 thread per run, 4 runs in parallel; log scale",
             ha="center", fontsize=8, color=TEXT_2)
    fig.tight_layout()
    _save(fig, out, "throughput")


# ---------------------------------------------------------------------- tables
def compute_stats(runs, n_final, baseline="dqn"):
    rows = []
    base_seed = base_eps = None
    if baseline in runs:
        base_seed = np.array([final_scores(r, n_final) for r in runs[baseline]])
        base_eps = np.concatenate([final_episodes(r, n_final) for r in runs[baseline]])
    rand_level = (np.mean([final_scores(r, n_final) for r in runs["random"]])
                  if "random" in runs else None)
    for v in present(runs, include_random=True):
        rs = runs[v]
        seed_scores = np.array([final_scores(r, n_final) for r in rs])
        eps = np.concatenate([final_episodes(r, n_final) for r in rs])
        best = np.array([r["eval"]["return_raw_mean"].max() for r in rs])
        aucs = np.array([auc_score(r) for r in rs])
        row = {
            "variant": v,
            "label": LABELS[v],
            "seeds": len(rs),
            "final_mean": float(seed_scores.mean()),
            "final_std": float(seed_scores.std(ddof=1)) if len(rs) > 1 else 0.0,
            "final_seed_scores": seed_scores.tolist(),
            "episodes_n": int(len(eps)),
            "episodes_median": float(np.median(eps)),
            "episodes_q1": float(np.percentile(eps, 25)),
            "episodes_q3": float(np.percentile(eps, 75)),
            "episodes_max": float(eps.max()),
            "best_eval_mean": float(best.mean()),
            "auc_mean": float(aucs.mean()),
            "train_episode_length_mean": float(np.mean([r["train"]["length"].mean() for r in rs])),
            "steps_per_s": float(np.mean([r["summary"]["train_steps_per_s"] for r in rs])),
            "wall_time_min": float(np.mean([r["summary"]["wall_time_s"] for r in rs]) / 60),
            "num_parameters": int(rs[0]["summary"]["num_parameters"]),
            "vs_random_pct": (float(100 * (seed_scores.mean() - rand_level) / rand_level)
                              if rand_level else None),
        }
        if base_seed is not None and v != baseline:
            # pooled evaluation episodes, non-parametric (two-sided)
            row["mannwhitney_p_vs_dqn"] = float(
                stats.mannwhitneyu(eps, base_eps, alternative="two-sided").pvalue)
            # seed-level final scores (n = seeds per group), Welch's t-test
            row["welch_p_vs_dqn"] = (float(stats.ttest_ind(seed_scores, base_seed,
                                                           equal_var=False).pvalue)
                                     if len(rs) > 1 and len(base_seed) > 1 else None)
        rows.append(row)
    return rows


def _p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "–"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_tables(rows, out, n_final):
    header = ["Variant", "Seeds", "Final score (mean ± SD)", "Median [IQR] of episodes",
              "Best eval", "AUC", "vs. random", "p (MWU)", "p (Welch)", "Steps/s",
              "Time (min)", "Params"]
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    tex = [
        r"\begin{tabular}{lrrrrrrrrrrr}",
        r"\toprule",
        " & ".join(header).replace("±", r"$\pm$").replace("%", r"\%") + r" \\",
        r"\midrule",
    ]
    for r in rows:
        vs = "–" if r["vs_random_pct"] is None or r["variant"] == "random" else f"{r['vs_random_pct']:+.0f}%"
        cells = [
            r["label"], str(r["seeds"]), f"{r['final_mean']:.0f} ± {r['final_std']:.0f}",
            f"{r['episodes_median']:.0f} [{r['episodes_q1']:.0f}–{r['episodes_q3']:.0f}]",
            f"{r['best_eval_mean']:.0f}", f"{r['auc_mean']:.0f}", vs,
            _p(r.get("mannwhitney_p_vs_dqn")), _p(r.get("welch_p_vs_dqn")),
            f"{r['steps_per_s']:.0f}", f"{r['wall_time_min']:.0f}",
            f"{r['num_parameters'] / 1e6:.2f}M" if r["num_parameters"] else "0",
        ]
        md.append("| " + " | ".join(cells) + " |")
        tex.append(" & ".join(c.replace("±", r"$\pm$").replace("%", r"\%")
                              .replace("<", r"$<$") for c in cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    note = (f"\nFinal score: per-seed mean of the last {n_final} evaluation rounds "
            "(each 5 episodes), then mean ± SD across seeds. Median [IQR]: pooled final "
            "evaluation episodes. AUC: time-averaged evaluation score over training. "
            "p (MWU): two-sided Mann-Whitney U on pooled final evaluation episodes vs DQN. "
            "p (Welch): Welch's t-test on per-seed final scores vs DQN (very low power "
            "with 3 seeds).\n")
    with open(os.path.join(out, "results_table.md"), "w") as f:
        f.write("\n".join(md) + "\n" + note)
    with open(os.path.join(out, "results_table.tex"), "w") as f:
        f.write("\n".join(tex) + "\n")
    print("wrote results_table.md / results_table.tex")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default="runs/main")
    parser.add_argument("--out", default="results")
    parser.add_argument("--final-evals", type=int, default=3)
    parser.add_argument("--window", type=int, default=20, help="rolling window (episodes)")
    args = parser.parse_args()

    runs = load_runs(args.runs)
    if not runs:
        raise SystemExit(f"no finished runs under {args.runs}")
    print("runs:", {v: len(rs) for v, rs in runs.items()})
    os.makedirs(args.out, exist_ok=True)

    fig_eval_curves(runs, args.out, args.final_evals)
    fig_eval_small_multiples(runs, args.out, args.final_evals)
    fig_train_curves(runs, args.out, args.window)
    fig_train_curves(runs, args.out, args.window, column="length", name="episode_length",
                     ylabel="Training episode length (agent steps)",
                     title=f"Episode length / survival ({args.window}-episode rolling mean)")
    fig_final_performance(runs, args.out, args.final_evals)
    fig_dqn_diagnostics(runs, args.out, args.window)
    fig_ppo_diagnostics(runs, args.out)
    fig_schedules(runs, args.out)
    fig_throughput(runs, args.out)

    rows = compute_stats(runs, args.final_evals)
    write_tables(rows, args.out, args.final_evals)
    with open(os.path.join(args.out, "stats.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print(open(os.path.join(args.out, "results_table.md")).read())


if __name__ == "__main__":
    main()
