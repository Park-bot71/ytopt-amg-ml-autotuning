"""5-seed confirmation on the UNTOUCHED Fashion-MNIST test set for Phase 2B learners."""

import argparse
import csv
import glob
import json
import os
import statistics
import subprocess
import sys
import pandas as pd


def run_test_confirm(worker_py, data_npz, cfg, cpu_threads, max_iter, seed):
    env = os.environ.copy()
    for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        env[var] = str(cpu_threads)

    cmd = [
        sys.executable,
        worker_py,
        "--data-npz", data_npz,
        "--lr", repr(float(cfg["p0"])),
        "--batch-size", str(int(cfg["p1"])),
        "--model-size", str(cfg["p2"]),
        "--alpha", repr(float(cfg["p3"])),
        "--activation", str(cfg["p4"]),
        "--data-fraction", "1.0",
        "--max-iter", str(max_iter),
        "--seed", str(seed),
        "--eval-test",
    ]
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line.split("RESULT_JSON:", 1)[1])
    raise RuntimeError(f"Missing RESULT_JSON: {proc.stdout}")


def main():
    parser = argparse.ArgumentParser(description="Confirm Phase 2B winners on untouched test set")
    parser.add_argument(
        "--learners-dir",
        default=os.path.expanduser("~/BT2024121/proj/phase2_ml/learners"),
    )
    parser.add_argument(
        "--data-npz",
        default=os.path.expanduser("~/BT2024121/proj/phase2_ml/data/fashion_mnist_splits.npz"),
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.expanduser("~/BT2024121/proj/phase2_ml/confirm"),
    )
    parser.add_argument("--cpu-threads", type=int, default=1)
    parser.add_argument("--max-iter", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    worker_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_mlp_worker.py")

    candidates = {
        "Baseline": {"p0": 1e-3, "p1": 128, "p2": "128", "p3": 1e-4, "p4": "relu"},
    }

    for learner in ["RF", "ET", "GBRT", "DUMMY"]:
        csvs = sorted(glob.glob(os.path.join(args.learners_dir, learner.lower(), "seed_*", "results.csv")))
        if not csvs:
            print(f"Warning: no results found for {learner}")
            continue
        dfs = [pd.read_csv(p) for p in csvs]
        all_df = pd.concat(dfs, ignore_index=True)
        valid_df = all_df[all_df["valid"] == 1]
        best = valid_df.loc[valid_df["VAL_ERROR"].idxmin()]
        candidates[learner] = {
            "p0": float(best["p0"]),
            "p1": int(best["p1"]),
            "p2": str(best["p2"]),
            "p3": float(best["p3"]),
            "p4": str(best["p4"]),
            "best_search_val_acc": float(best["val_acc"]),
        }

    seeds = [1001, 1002, 1003, 1004, 1005]
    raw_rows = []
    summary = {}

    for name, cfg in candidates.items():
        print(f"\n=== Confirming {name}: {cfg} ===")
        test_accs, val_accs, times = [], [], []
        for s in seeds:
            res = run_test_confirm(worker_py, args.data_npz, cfg, args.cpu_threads, args.max_iter, s)
            test_accs.append(res["test_acc"])
            val_accs.append(res["val_acc"])
            times.append(res["train_time_s"])
            raw_rows.append({
                "method": name,
                "seed": s,
                "val_acc": res["val_acc"],
                "test_acc": res["test_acc"],
                "train_time_s": res["train_time_s"],
            })
            print(f"  seed={s} -> val_acc={res['val_acc']*100:.2f}% | test_acc={res['test_acc']*100:.2f}% | time={res['train_time_s']:.2f}s")

        summary[name] = {
            "config": cfg,
            "test_acc_mean": round(statistics.mean(test_accs), 5),
            "test_acc_std": round(statistics.stdev(test_accs), 5),
            "val_acc_mean": round(statistics.mean(val_accs), 5),
            "train_time_mean_s": round(statistics.mean(times), 3),
            "train_time_std_s": round(statistics.stdev(times), 3),
        }

    with open(os.path.join(args.out_dir, "ml_confirmation_runs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "seed", "val_acc", "test_acc", "train_time_s"])
        w.writeheader()
        w.writerows(raw_rows)

    with open(os.path.join(args.out_dir, "ml_confirmation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FINAL UNTOUCHED TEST-SET CONFIRMATION (5 SEEDS) ===")
    for name, s in summary.items():
        print(
            f"{name:10s}: test_acc = {s['test_acc_mean']*100:.2f}% +/- {s['test_acc_std']*100:.2f}% | "
            f"train_time = {s['train_time_mean_s']:.2f} +/- {s['train_time_std_s']:.2f}s"
        )


if __name__ == "__main__":
    main()
