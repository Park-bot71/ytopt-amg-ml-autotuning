"""Generate clean Phase 1 AMG figures for biweekly updates and final presentation."""

import argparse
import json
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description="Plot Phase 1 AMG autotuning results")
    parser.add_argument(
        "--results-csv",
        default=os.path.expanduser("~/BT2024121/proj/phase1_amg/search_rf/results.csv"),
    )
    parser.add_argument(
        "--confirm-json",
        default=os.path.expanduser("~/BT2024121/proj/phase1_amg/confirm/confirmation_summary.json"),
    )
    parser.add_argument(
        "--fig-dir",
        default=os.path.expanduser("~/BT2024121/proj/figures"),
    )
    args = parser.parse_args()

    os.makedirs(args.fig_dir, exist_ok=True)
    df = pd.read_csv(args.results_csv)
    with open(args.confirm_json, "r", encoding="utf-8") as f:
        conf = json.load(f)

    valid = df[df["valid"] == 1].copy()
    valid["best_so_far"] = valid["RUNTIME"].cummin()

    b20_med = conf["summaries"]["baseline_20t"]["median_s"]
    b10_med = conf["summaries"]["baseline_10t"]["median_s"]

    # Figure 1: Convergence curve (mirrors paper Fig. 11a / 12a)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(valid["eval_id"], valid["RUNTIME"], "o-", alpha=0.55, label="Trial median runtime")
    ax.plot(valid["eval_id"], valid["best_so_far"], "s-", linewidth=2.2, label="Best found so far")
    ax.axhline(b20_med, color="red", linestyle="--", linewidth=1.6, label=f"Baseline 20 threads ({b20_med:.3f} s)")
    ax.axhline(b10_med, color="orange", linestyle=":", linewidth=1.6, label=f"Baseline 10 threads ({b10_med:.3f} s)")
    ax.set_xlabel("Evaluation Number")
    ax.set_ylabel("AMG Runtime (seconds, lower is better)")
    ax.set_title("Phase 1: Scaled Single-Node AMG 1.2 Autotuning (ytopt RF + LCB)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out1 = os.path.join(args.fig_dir, "phase1_amg_convergence.png")
    fig.savefig(out1, dpi=180)
    plt.close(fig)

    # Figure 2: Overhead + 5-Run Confirmation Bar Chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.plot(df["eval_id"], df["compile_sec"], "o-", label="Compile time (s)")
    ax1.plot(df["eval_id"], df["gen_sec"], "s-", label="ytopt surrogate time (s)")
    ax1.set_xlabel("Evaluation Number")
    ax1.set_ylabel("Overhead per Evaluation (seconds)")
    ax1.set_title("Per-Trial Compile & ytopt Surrogate Overhead")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    labels = ["Baseline\n(20 threads)", "Baseline\n(10 threads)", "ytopt Best\n(Confirmed)"]
    keys = ["baseline_20t", "baseline_10t", "ytopt_best"]
    means = [conf["summaries"][k]["mean_s"] for k in keys]
    stds = [conf["summaries"][k]["std_s"] for k in keys]
    colors = ["#d9534f", "#f0ad4e", "#2b8cbe"]
    bars = ax2.bar(labels, means, yerr=stds, capsize=6, color=colors, alpha=0.88)
    for bar, m, s in zip(bars, means, stds):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            m + s + 0.015,
            f"{m:.3f}±{s:.3f}s",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax2.set_ylim(1.30, max(m + s for m, s in zip(means, stds)) + 0.08)
    ax2.set_ylabel("Runtime (seconds, zoomed y-axis)")
    ax2.set_title("5-Run Interleaved Confirmation on master")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    out2 = os.path.join(args.fig_dir, "phase1_amg_overhead_and_confirm.png")
    fig.savefig(out2, dpi=180)
    plt.close(fig)

    print("Saved figures:", out1, "and", out2)


if __name__ == "__main__":
    main()
