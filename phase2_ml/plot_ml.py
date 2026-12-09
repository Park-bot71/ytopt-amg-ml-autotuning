"""Generate clean Phase 2 ML figures (convergence, Pareto/threads, and confirmed test accuracy)."""

import argparse
import glob
import json
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def pareto_front(xs, ys):
    """Return indices of non-dominated points (minimize x=time, maximize y=acc)."""
    order = np.argsort(xs)
    best_y = -1.0
    front = []
    for idx in order:
        if ys[idx] > best_y:
            front.append(idx)
            best_y = ys[idx]
    return front


def main():
    parser = argparse.ArgumentParser(description="Plot Phase 2 ML results")
    parser.add_argument("--phase2-dir", default=os.path.expanduser("~/BT2024121/proj/phase2_ml"))
    parser.add_argument("--fig-dir", default=os.path.expanduser("~/BT2024121/proj/figures"))
    args = parser.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)

    # 1. Learner convergence comparison (RF vs ET vs GBRT vs DUMMY across 3 seeds)
    learners = ["RF", "ET", "GBRT", "DUMMY"]
    colors = {"RF": "#1f77b4", "ET": "#2ca02c", "GBRT": "#ff7f0e", "DUMMY": "#7f7f7f"}
    baseline_json = os.path.join(args.phase2_dir, "baseline", "baseline_summary.json")
    baseline_err = None
    if os.path.exists(baseline_json):
        with open(baseline_json, "r", encoding="utf-8") as f:
            baseline_err = json.load(f)["baseline_val_error"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    gen_overheads = {}

    for lrn in learners:
        csvs = sorted(glob.glob(os.path.join(args.phase2_dir, "learners", lrn.lower(), "seed_*", "results.csv")))
        if not csvs:
            continue
        curves = []
        overheads = []
        for path in csvs:
            df = pd.read_csv(path)
            curves.append(df["VAL_ERROR"].cummin().values)
            if "gen_sec" in df.columns:
                overheads.extend(df["gen_sec"].iloc[1:].values.tolist())
        min_len = min(len(c) for c in curves)
        mat = np.vstack([c[:min_len] for c in curves])
        xs = np.arange(1, min_len + 1)
        mean_c = mat.mean(axis=0)
        std_c = mat.std(axis=0)
        ax1.plot(xs, mean_c * 100, linewidth=2.2, color=colors[lrn], label=f"{lrn} (final {mean_c[-1]*100:.2f}%)")
        ax1.fill_between(xs, (mean_c - std_c) * 100, (mean_c + std_c) * 100, color=colors[lrn], alpha=0.16)
        gen_overheads[lrn] = (float(np.mean(overheads)), float(np.std(overheads))) if overheads else (0.0, 0.0)

    if baseline_err is not None:
        ax1.axhline(baseline_err * 100, color="red", linestyle="--", linewidth=1.5, label=f"Default baseline ({baseline_err*100:.2f}%)")
    ax1.set_xlabel("Evaluation Number")
    ax1.set_ylabel("Best-So-Far Validation Error (%, lower is better)")
    ax1.set_title("Phase 2B: Search-Learner Convergence (3 Seeds, Mean ± Std)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    if gen_overheads:
        names = list(gen_overheads.keys())
        means = [gen_overheads[n][0] for n in names]
        stds = [gen_overheads[n][1] for n in names]
        bars = ax2.bar(names, means, yerr=stds, capsize=5, color=[colors[n] for n in names], alpha=0.85)
        for b, m, s in zip(bars, means, stds):
            ax2.text(
                b.get_x() + b.get_width() / 2,
                m + s + 0.05,
                f"{m:.2f}±{s:.2f}s",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax2.set_ylim(0, max(m + s for m, s in zip(means, stds)) + 0.30)
        ax2.set_ylabel("Surrogate Ask/Tell Overhead per Step (seconds)")
        ax2.set_title("ytopt Surrogate Overhead by Learner")
        ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    out1 = os.path.join(args.fig_dir, "phase2_learner_convergence.png")
    fig.savefig(out1, dpi=180)
    plt.close(fig)

    # 2. Thread scaling + Accuracy vs Training Time Pareto Frontier
    thread_csv = os.path.join(args.phase2_dir, "baseline", "thread_scaling.csv")
    tradeoff_csv = os.path.join(args.phase2_dir, "tradeoff", "results.csv")
    if os.path.exists(thread_csv) and os.path.exists(tradeoff_csv):
        tdf = pd.read_csv(thread_csv)
        pdf = pd.read_csv(tradeoff_csv)
        pdf = pdf[pdf["valid"] == 1].copy()

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
        ax1.plot(tdf["cpu_threads"], tdf["train_time_s"], "o-", linewidth=2, color="#1f77b4")
        for _, r in tdf.iterrows():
            ax1.annotate(f"{r['train_time_s']:.1f}s", (r["cpu_threads"], r["train_time_s"]),
                         textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
        ax1.set_ylim(tdf["train_time_s"].min() - 0.15, tdf["train_time_s"].max() + 0.22)
        ax1.set_xlabel("CPU Threads (OMP / OpenBLAS)")
        ax1.set_ylabel("Training Time (seconds)")
        ax1.set_title("Baseline MLP Thread Scaling on master")
        ax1.grid(True, alpha=0.3)

        sc = ax2.scatter(
            pdf["train_time_s"], pdf["val_acc"] * 100,
            c=pdf["p5"], cmap="viridis", s=55, alpha=0.85, edgecolors="k", linewidth=0.4
        )
        cbar = fig.colorbar(sc, ax=ax2)
        cbar.set_label("Training Data Fraction")
        front = pareto_front(pdf["train_time_s"].values, (pdf["val_acc"] * 100).values)
        ax2.plot(
            pdf["train_time_s"].values[front],
            (pdf["val_acc"] * 100).values[front],
            "r--", linewidth=1.8, label="Pareto Frontier"
        )
        ax2.set_xlabel("Training Time (seconds, lower is better)")
        ax2.set_ylabel("Validation Accuracy (%, higher is better)")
        ax2.set_title("Phase 2A: Accuracy vs. Time Pareto Tradeoff")
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        fig.tight_layout(w_pad=2.5)
        out2 = os.path.join(args.fig_dir, "phase2_pareto_and_threads.png")
        fig.savefig(out2, dpi=180)
        plt.close(fig)

    # 3. Untouched Test-Set Confirmation Bar Chart
    conf_json = os.path.join(args.phase2_dir, "confirm", "ml_confirmation_summary.json")
    if os.path.exists(conf_json):
        with open(conf_json, "r", encoding="utf-8") as f:
            conf = json.load(f)
        names = list(conf.keys())
        means = [conf[n]["test_acc_mean"] * 100 for n in names]
        stds = [conf[n]["test_acc_std"] * 100 for n in names]
        bar_colors = ["#d9534f" if n == "Baseline" else colors.get(n, "#2b8cbe") for n in names]

        fig, ax = plt.subplots(figsize=(8, 4.8))
        bars = ax.bar(names, means, yerr=stds, capsize=6, color=bar_colors, alpha=0.88)
        for b, m, s in zip(bars, means, stds):
            ax.text(
                b.get_x() + b.get_width() / 2,
                m + s + 0.08,
                f"{m:.2f}% ± {s:.2f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_ylim(max(0, min(means) - 1.5), min(100, max(m + s for m, s in zip(means, stds)) + 0.7))
        ax.set_ylabel("Untouched Test Accuracy (%, mean ± std over 5 seeds)")
        ax.set_title("Phase 2B: Confirmed Fashion-MNIST Test Accuracy by Search Learner")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        out3 = os.path.join(args.fig_dir, "phase2_test_confirmation.png")
        fig.savefig(out3, dpi=180)
        plt.close(fig)

    print("Phase 2 plotting complete in:", args.fig_dir)


if __name__ == "__main__":
    main()
