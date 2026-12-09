"""Cross-domain (HPC AMG vs. ML Fashion-MNIST) learner comparison & parameter importance analysis.

Computes:
  1. Phase 1 AMG 4-learner comparison metrics (RF, ET, GBRT, DUMMY): best runtime,
     post-exploration median (evals 9..40), # of catastrophic OMP_PROC_BIND=master hits,
     surrogate gen_sec, and 5-run interleaved confirmation stats.
  2. Parameter importance via BOTH RandomForest permutation/impurity importance AND
     one-way eta-squared (variance explained) across all 160 Phase 1 AMG trials and
     all 419 valid Phase 2B ML trials.
  3. Two crisp publication-ready figures:
     - phase1_amg_4learners.png
     - cross_domain_comparison.png
"""

import argparse
import glob
import json
import os
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance


LEARNERS = ["RF", "ET", "GBRT", "DUMMY"]
COLORS = {"RF": "#1f77b4", "ET": "#2ca02c", "GBRT": "#ff7f0e", "DUMMY": "#7f7f7f"}


def eta_squared_categorical(df: pd.DataFrame, col: str, target: str) -> float:
    """Compute one-way ANOVA eta^2 (fraction of target variance explained by factor)."""
    y = df[target].astype(float).values
    grand_mean = np.mean(y)
    ss_total = np.sum((y - grand_mean) ** 2)
    if ss_total <= 0:
        return 0.0
    ss_between = 0.0
    for _, grp in df.groupby(col):
        gy = grp[target].astype(float).values
        ss_between += len(gy) * (np.mean(gy) - grand_mean) ** 2
    return float(ss_between / ss_total)


def compute_amg_importance(all_amg: pd.DataFrame):
    """Compute RF permutation importance + eta^2 for AMG's 7 knobs."""
    pretty = {
        "p0": "OMP_NUM_THREADS",
        "p1": "OMP_PLACES",
        "p2": "unroll(3)",
        "p3": "omp parallel for",
        "p4": "unroll(6)",
        "p5": "OMP_PROC_BIND",
        "p6": "OMP_SCHEDULE",
    }
    eta = {}
    for col, label in pretty.items():
        eta[label] = round(eta_squared_categorical(all_amg, col, "RUNTIME"), 4)

    # Encode features for permutation importance
    X = pd.DataFrame()
    X["OMP_NUM_THREADS"] = all_amg["p0"].astype(float)
    for col in ["p1", "p2", "p3", "p4", "p5", "p6"]:
        X[pretty[col]] = pd.Categorical(all_amg[col].astype(str)).codes
    y = all_amg["RUNTIME"].astype(float).values

    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X, y)
    perm = permutation_importance(rf, X, y, n_repeats=20, random_state=42)
    imp_raw = np.maximum(perm.importances_mean, 0.0)
    imp_norm = imp_raw / (imp_raw.sum() + 1e-12)
    rf_imp = {col: round(float(val), 4) for col, val in zip(X.columns, imp_norm)}
    return {"eta_squared": eta, "rf_perm_importance": rf_imp}


def compute_ml_importance(all_ml: pd.DataFrame):
    """Compute RF permutation importance + binned eta^2 for Fashion-MNIST's 5 knobs."""
    df = all_ml[all_ml["valid"] == 1].copy()
    X = pd.DataFrame()
    X["learning_rate (log)"] = np.log10(df["p0"].astype(float))
    X["batch_size"] = df["p1"].astype(float)
    X["model_size"] = pd.Categorical(df["p2"].astype(str)).codes
    X["alpha (log)"] = np.log10(df["p3"].astype(float))
    X["activation"] = pd.Categorical(df["p4"].astype(str)).codes
    y = df["VAL_ERROR"].astype(float).values

    rf = RandomForestRegressor(n_estimators=200, random_state=42)
    rf.fit(X, y)
    perm = permutation_importance(rf, X, y, n_repeats=20, random_state=42)
    imp_raw = np.maximum(perm.importances_mean, 0.0)
    imp_norm = imp_raw / (imp_raw.sum() + 1e-12)
    rf_imp = {col: round(float(val), 4) for col, val in zip(X.columns, imp_norm)}

    # Also compute eta^2 (binning continuous log-lr and log-alpha into 5 quantiles)
    df_eta = df.copy()
    df_eta["lr_bin"] = pd.qcut(np.log10(df["p0"].astype(float)), q=5, duplicates="drop")
    df_eta["alpha_bin"] = pd.qcut(np.log10(df["p3"].astype(float)), q=5, duplicates="drop")
    eta = {
        "learning_rate (log)": round(eta_squared_categorical(df_eta, "lr_bin", "VAL_ERROR"), 4),
        "batch_size": round(eta_squared_categorical(df_eta, "p1", "VAL_ERROR"), 4),
        "model_size": round(eta_squared_categorical(df_eta, "p2", "VAL_ERROR"), 4),
        "alpha (log)": round(eta_squared_categorical(df_eta, "alpha_bin", "VAL_ERROR"), 4),
        "activation": round(eta_squared_categorical(df_eta, "p4", "VAL_ERROR"), 4),
    }
    return {"eta_squared": eta, "rf_perm_importance": rf_imp}


def main():
    parser = argparse.ArgumentParser(description="Cross-domain HPC vs ML analysis & plots")
    parser.add_argument("--proj-dir", default=os.path.expanduser("~/BT2024121/proj"))
    args = parser.parse_args()

    p1_dir = os.path.join(args.proj_dir, "phase1_amg")
    p2_dir = os.path.join(args.proj_dir, "phase2_ml")
    fig_dir = os.path.join(args.proj_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # --- Load Phase 1 AMG 4-learner results ---
    amg_dfs = {}
    amg_stats = {}
    for lrn in LEARNERS:
        path = os.path.join(p1_dir, f"search_{lrn.lower()}", "results.csv")
        df = pd.read_csv(path, keep_default_na=False)
        df["RUNTIME"] = df["RUNTIME"].astype(float)
        df["valid"] = df["valid"].astype(int)
        df["gen_sec"] = df["gen_sec"].astype(float)
        df["compile_sec"] = df["compile_sec"].astype(float)
        df["learner"] = lrn
        amg_dfs[lrn] = df

        vdf = df[df["valid"] == 1]
        post = vdf[vdf["eval_id"].astype(int) > 8]
        best_idx = vdf["RUNTIME"].idxmin()
        amg_stats[lrn] = {
            "n_evals": int(len(df)),
            "n_valid": int(len(vdf)),
            "best_median_s": round(float(vdf.loc[best_idx, "RUNTIME"]), 4),
            "best_eval_id": int(vdf.loc[best_idx, "eval_id"]),
            "post_init_median_s": round(float(post["RUNTIME"].median()), 4),
            "post_init_mean_s": round(float(post["RUNTIME"].mean()), 4),
            "master_bind_hits_total": int((df["p5"] == "master").sum()),
            "master_bind_hits_post_init": int((df[df["eval_id"].astype(int) > 8]["p5"] == "master").sum()),
            "mean_gen_sec": round(float(df["gen_sec"].iloc[1:].mean()), 3),
            "std_gen_sec": round(float(df["gen_sec"].iloc[1:].std()), 3),
        }

    all_amg = pd.concat(list(amg_dfs.values()), ignore_index=True)
    all_amg_valid = all_amg[all_amg["valid"] == 1].copy()
    amg_imp = compute_amg_importance(all_amg_valid)

    # Load AMG 4-learner confirmation if available
    amg_conf_path = os.path.join(p1_dir, "confirm_all", "amg_4learners_confirm.json")
    amg_conf = None
    if os.path.exists(amg_conf_path):
        with open(amg_conf_path, "r", encoding="utf-8") as f:
            amg_conf = json.load(f)

    # --- Load Phase 2B ML 4-learner results ---
    ml_all_list = []
    ml_stats = {}
    ml_curves = {}
    for lrn in LEARNERS:
        csvs = sorted(glob.glob(os.path.join(p2_dir, "learners", lrn.lower(), "seed_*", "results.csv")))
        bests, gens, curves, hits90 = [], [], [], []
        for path in csvs:
            df = pd.read_csv(path)
            df["learner"] = lrn
            ml_all_list.append(df)
            vdf = df[df["valid"] == 1]
            bests.append(float(vdf["val_acc"].max()) * 100.0)
            gens.extend(df["gen_sec"].iloc[1:].tolist())
            curves.append(df["VAL_ERROR"].cummin().values * 100.0)
            hit = vdf[vdf["val_acc"] >= 0.90]["eval_id"]
            hits90.append(int(hit.iloc[0]) if len(hit) > 0 else None)
        ml_curves[lrn] = np.vstack(curves)
        ml_stats[lrn] = {
            "seed_best_val_acc_pct": [round(x, 2) for x in bests],
            "mean_best_val_acc_pct": round(float(np.mean(bests)), 3),
            "std_best_val_acc_pct": round(float(np.std(bests, ddof=1)), 3),
            "seeds_reaching_90pct": sum(1 for h in hits90 if h is not None),
            "first_eval_90pct": hits90,
            "mean_gen_sec": round(float(np.mean(gens)), 3),
        }

    all_ml = pd.concat(ml_all_list, ignore_index=True)
    ml_imp = compute_ml_importance(all_ml)

    summary = {
        "phase1_amg_4learners": amg_stats,
        "phase1_amg_importance": amg_imp,
        "phase1_amg_confirm": amg_conf["summaries"] if amg_conf else None,
        "phase2_ml_4learners": ml_stats,
        "phase2_ml_importance": ml_imp,
    }
    out_json = os.path.join(p1_dir, "cross_domain_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== PHASE 1 AMG 4-LEARNER SUMMARY ===")
    for lrn in LEARNERS:
        s = amg_stats[lrn]
        print(
            f"{lrn:5s}: best={s['best_median_s']:.3f}s (eval {s['best_eval_id']:2d}) | "
            f"post-init mean={s['post_init_mean_s']:.3f}s med={s['post_init_median_s']:.3f}s | "
            f"master-hits(post-init)={s['master_bind_hits_post_init']}/{s['master_bind_hits_total']} | "
            f"gen={s['mean_gen_sec']:.2f}+/-{s['std_gen_sec']:.2f}s"
        )
    print("\n=== PARAMETER IMPORTANCE (RF Permutation / Eta^2) ===")
    print("AMG (160 trials):", amg_imp)
    print("ML  (419 trials):", ml_imp)

    # --- Figure A: Phase 1 AMG 4-Learner Comparison ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for lrn in LEARNERS:
        df = amg_dfs[lrn]
        best_curve = df["RUNTIME"].cummin()
        ax1.plot(
            df["eval_id"], best_curve, linewidth=2.2, color=COLORS[lrn],
            label=f"{lrn} (best {best_curve.iloc[-1]:.3f}s)"
        )
    if amg_conf:
        b20 = amg_conf["summaries"]["baseline_20t"]["median_s"]
        ax1.axhline(b20, color="red", linestyle="--", linewidth=1.4, label=f"Baseline 20t ({b20:.3f}s)")
    ax1.set_xlabel("Evaluation Number")
    ax1.set_ylabel("Best-So-Far AMG Runtime (s, lower is better)")
    ax1.set_title("Phase 1 AMG: 4-Learner Best-So-Far Convergence")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8.5)

    # Right panel: Post-exploration mean runtime (evals 9..40) showing avoidance of 6x master-bind cliffs
    means_post = [amg_stats[l]["post_init_mean_s"] for l in LEARNERS]
    master_hits = [amg_stats[l]["master_bind_hits_post_init"] for l in LEARNERS]
    bars = ax2.bar(LEARNERS, means_post, color=[COLORS[l] for l in LEARNERS], alpha=0.86)
    for b, m, h in zip(bars, means_post, master_hits):
        ax2.text(
            b.get_x() + b.get_width() / 2, m + 0.08,
            f"{m:.2f}s\n({h} master hits)",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold",
        )
    ax2.set_ylim(0, max(means_post) + 0.75)
    ax2.set_ylabel("Mean Trial Runtime in Evals 9–40 (s, lower is better)")
    ax2.set_title("Phase 1 AMG: Exploitation Efficiency (Evals 9–40)")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout(w_pad=2.5)
    out_fig1 = os.path.join(fig_dir, "phase1_amg_4learners.png")
    fig.savefig(out_fig1, dpi=180)
    plt.close(fig)

    # --- Figure B: Cross-Domain Comparison (HPC AMG vs ML Fashion-MNIST) + Parameter Importance ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Left panel: Parameter Importance in HPC AMG (sorted horizontal bars)
    amg_items = sorted(amg_imp["rf_perm_importance"].items(), key=lambda kv: kv[1])
    amg_labels = [k for k, _ in amg_items]
    amg_vals = [v * 100.0 for _, v in amg_items]
    bars1 = ax1.barh(amg_labels, amg_vals, color="#2b8cbe", alpha=0.88)
    for b, v in zip(bars1, amg_vals):
        ax1.text(v + 1.0, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax1.set_xlim(0, max(amg_vals) + 14)
    ax1.set_xlabel("Normalized Permutation Importance (%)")
    ax1.set_title("HPC Domain (AMG, n=160): Dominant Knobs")
    ax1.grid(True, axis="x", alpha=0.3)

    # Right panel: Parameter Importance in ML Fashion-MNIST (sorted horizontal bars)
    ml_items = sorted(ml_imp["rf_perm_importance"].items(), key=lambda kv: kv[1])
    ml_labels = [k for k, _ in ml_items]
    ml_vals = [v * 100.0 for _, v in ml_items]
    bars2 = ax2.barh(ml_labels, ml_vals, color="#e6550d", alpha=0.88)
    for b, v in zip(bars2, ml_vals):
        ax2.text(v + 1.0, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlim(0, max(ml_vals) + 14)
    ax2.set_xlabel("Normalized Permutation Importance (%)")
    ax2.set_title("ML Domain (Fashion-MNIST, n=419): Dominant Knobs")
    ax2.grid(True, axis="x", alpha=0.3)

    fig.tight_layout(w_pad=3.0)
    out_fig2 = os.path.join(fig_dir, "cross_domain_importance.png")
    fig.savefig(out_fig2, dpi=180)
    plt.close(fig)

    print("Saved cross-domain figures:", out_fig1, "and", out_fig2)
    print("Saved summary JSON:", out_json)


if __name__ == "__main__":
    main()
