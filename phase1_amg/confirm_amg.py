"""5-repeat verification of AMG baselines (20t & 10t) vs ytopt winning config.

Compiles the winning configuration from results.csv once, then runs:
  1. Unmodified AMG 1.2 binary at 20 threads (default OpenMP — paper's full-core rule)
  2. Unmodified AMG 1.2 binary at 10 threads (default OpenMP — best 1-NUMA-socket baseline)
  3. ytopt best valid configuration (exact pragmas + pre-launch OpenMP env vars)
Each configuration is evaluated 5 times (interleaved or back-to-back) with residual < 1e-6 verified.
"""

import argparse
import csv
import json
import os
import statistics
import tempfile
import pandas as pd

from amg_eval import (
    compile_amg_variant,
    run_amg_binary,
    substitute_code_mold,
)


def summarize(name: str, runtimes: list, residuals: list):
    return {
        "name": name,
        "n_runs": len(runtimes),
        "min_s": round(min(runtimes), 4),
        "median_s": round(statistics.median(runtimes), 4),
        "mean_s": round(statistics.mean(runtimes), 4),
        "std_s": round(statistics.stdev(runtimes), 4) if len(runtimes) > 1 else 0.0,
        "max_residual": max(residuals),
        "runtimes": runtimes,
    }


def main():
    parser = argparse.ArgumentParser(description="Confirm AMG baselines vs ytopt winner")
    parser.add_argument(
        "--results-csv",
        default=os.path.expanduser("~/BT2024121/proj/phase1_amg/search_rf/results.csv"),
    )
    parser.add_argument(
        "--amg-build-dir",
        default=os.path.expanduser("~/BT2024121/proj/phase1_amg/amg_build"),
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.expanduser("~/BT2024121/proj/phase1_amg/confirm"),
    )
    parser.add_argument("--grid-n", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--compiler", default="mpiicc")
    parser.add_argument("--omp-flag", default="-qopenmp")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.results_csv, keep_default_na=False)
    valid_df = df[df["valid"].astype(int) == 1].copy()
    if valid_df.empty:
        raise RuntimeError("No valid evaluations found in results.csv!")

    valid_df["RUNTIME"] = valid_df["RUNTIME"].astype(float)
    best_row = valid_df.loc[valid_df["RUNTIME"].idxmin()]
    best_params = {f"p{i}": str(best_row[f"p{i}"]) for i in range(7)}
    print("Winning config from search:", best_params)
    print(f"Search median runtime: {best_row['RUNTIME']:.3f}s (eval_id={best_row['eval_id']})")

    orig_bin = os.path.join(args.amg_build_dir, "test", "amg2013")
    mold_path = os.path.join(args.amg_build_dir, "autotuning", "mmp.c")

    with tempfile.TemporaryDirectory(prefix="amg_confirm_", dir="/tmp") as tmpdir:
        win_c = os.path.join(tmpdir, "winner.c")
        win_bin = os.path.join(tmpdir, "winner_bin")
        substitute_code_mold(mold_path, win_c, best_params)
        ok, csec, err = compile_amg_variant(
            args.amg_build_dir, win_c, win_bin, compiler=args.compiler, omp_flag=args.omp_flag
        )
        if not ok:
            raise RuntimeError(f"Failed to compile winning variant: {err}")
        print(f"Compiled winning variant in {csec:.2f}s. Running {args.repeats} interleaved repeats...")

        # Interleave runs across all 3 configs so any load drift affects them equally
        records = {"baseline_20t": ([], []), "baseline_10t": ([], []), "ytopt_best": ([], [])}
        rows = []

        for r in range(1, args.repeats + 1):
            for label, bpath, th, pl, pb, sch in [
                ("baseline_20t", orig_bin, 20, None, None, None),
                ("baseline_10t", orig_bin, 10, None, None, None),
                (
                    "ytopt_best",
                    win_bin,
                    int(best_params["p0"]),
                    best_params["p1"],
                    best_params["p5"],
                    best_params["p6"],
                ),
            ]:
                out = run_amg_binary(
                    bin_file=bpath,
                    omp_threads=th,
                    omp_places=pl,
                    omp_proc_bind=pb,
                    omp_schedule=sch,
                    grid_n=args.grid_n,
                    repeats=1,
                )
                if out["valid"] != 1:
                    raise RuntimeError(f"Confirmation run failed for {label}: {out}")
                rt = out["runtimes"][0]
                res = out["max_residual"]
                records[label][0].append(rt)
                records[label][1].append(res)
                rows.append(
                    {
                        "repeat": r,
                        "config": label,
                        "runtime_s": rt,
                        "residual": res,
                        "load_1m": round(os.getloadavg()[0], 2),
                    }
                )
                print(f"  repeat {r} | {label:13s} | {rt:.3f}s | res={res:.2e}")

    summaries = {k: summarize(k, v[0], v[1]) for k, v in records.items()}
    b20_min = summaries["baseline_20t"]["min_s"]
    b20_med = summaries["baseline_20t"]["median_s"]
    b10_med = summaries["baseline_10t"]["median_s"]
    w_min = summaries["ytopt_best"]["min_s"]
    w_med = summaries["ytopt_best"]["median_s"]

    report = {
        "best_params": best_params,
        "summaries": summaries,
        "improvement_vs_b20_min_pct": round(100.0 * (b20_min - w_min) / b20_min, 2),
        "improvement_vs_b20_median_pct": round(100.0 * (b20_med - w_med) / b20_med, 2),
        "improvement_vs_b10_median_pct": round(100.0 * (b10_med - w_med) / b10_med, 2),
    }

    with open(os.path.join(args.out_dir, "confirmation_runs.csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["repeat", "config", "runtime_s", "residual", "load_1m"])
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(args.out_dir, "confirmation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== CONFIRMATION SUMMARY (5 INTERLEAVED RUNS) ===")
    for k, s in summaries.items():
        print(
            f"{k:14s}: min={s['min_s']:.3f}s | median={s['median_s']:.3f}s | "
            f"mean={s['mean_s']:.3f} +/- {s['std_s']:.3f}s | max_res={s['max_residual']:.2e}"
        )
    print(f"Speedup vs 20t baseline (paper min rule):  {report['improvement_vs_b20_min_pct']:+.2f}%")
    print(f"Speedup vs 20t baseline (median):          {report['improvement_vs_b20_median_pct']:+.2f}%")
    print(f"Speedup vs 10t NUMA baseline (median):     {report['improvement_vs_b10_median_pct']:+.2f}%")


if __name__ == "__main__":
    main()
