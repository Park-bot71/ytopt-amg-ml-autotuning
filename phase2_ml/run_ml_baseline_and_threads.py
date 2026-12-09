"""Phase 2A setup check: CPU thread scaling, data-fraction pilot, and 4-learner ConfigSpace test."""

import argparse
import csv
import json
import os
import subprocess
import sys

import ConfigSpace as CS
import ConfigSpace.hyperparameters as CSH
from ytopt.search.optimizer import Optimizer


def run_worker(worker_py, data_npz, threads, data_fraction=1.0, max_iter=20, seed=42):
    env = os.environ.copy()
    for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        env[var] = str(threads)

    cmd = [
        sys.executable,
        worker_py,
        "--data-npz", data_npz,
        "--lr", "0.001",
        "--batch-size", "128",
        "--model-size", "128",
        "--alpha", "0.0001",
        "--activation", "relu",
        "--data-fraction", str(data_fraction),
        "--max-iter", str(max_iter),
        "--seed", str(seed),
    ]
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)
    if proc.returncode != 0:
        raise RuntimeError(f"Worker failed: {proc.stderr}")
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line.split("RESULT_JSON:", 1)[1])
    raise RuntimeError(f"No RESULT_JSON found in output: {proc.stdout}")


def test_ml_configspace():
    cs = CS.ConfigurationSpace(seed=101)
    cs.add_hyperparameters([
        CSH.UniformFloatHyperparameter("p0", lower=1e-4, upper=1e-2, default_value=1e-3, log=True),
        CSH.OrdinalHyperparameter("p1", sequence=[32, 64, 128, 256, 512], default_value=128),
        CSH.CategoricalHyperparameter("p2", choices=["64", "128", "256", "128_64", "256_128"], default_value="128"),
        CSH.UniformFloatHyperparameter("p3", lower=1e-5, upper=1e-2, default_value=1e-4, log=True),
        CSH.CategoricalHyperparameter("p4", choices=["relu", "tanh"], default_value="relu"),
    ])
    print("=== Verifying 4 learners on exact Phase 2 ML ConfigSpace (with log-uniform floats) ===")
    for learner in ["RF", "ET", "GBRT", "DUMMY"]:
        opt = Optimizer(
            num_workers=1, space=cs, learner=learner,
            acq_func="LCB", liar_strategy="cl_max",
            set_KAPPA=1.96, set_SEED=101, set_NI=3,
        )
        for i in range(5):
            pt = opt.ask_initial(1)[0] if i == 0 else list(opt.ask(1))[0][0]
            opt.tell([(pt, 0.15 + 0.01 * i)])
        nxt = list(opt.ask(1))[0][0]
        print(f"  {learner:5s}: OK -> next lr={nxt['p0']:.5f}, bs={nxt['p1']}, size={nxt['p2']}, act={nxt['p4']}")


def main():
    parser = argparse.ArgumentParser(description="Phase 2A baseline & thread scaling")
    parser.add_argument(
        "--data-npz",
        default=os.path.expanduser("~/BT2024121/proj/phase2_ml/data/fashion_mnist_splits.npz"),
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.expanduser("~/BT2024121/proj/phase2_ml/baseline"),
    )
    parser.add_argument("--max-iter", type=int, default=20)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    worker_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_mlp_worker.py")

    test_ml_configspace()

    print("\n=== Baseline MLP Thread Scaling (data_fraction=1.0, max_iter=%d) ===" % args.max_iter)
    thread_rows = []
    for th in [1, 2, 4, 8, 10, 20]:
        res = run_worker(worker_py, args.data_npz, threads=th, data_fraction=1.0, max_iter=args.max_iter)
        res["cpu_threads"] = th
        res["load_1m"] = round(os.getloadavg()[0], 2)
        thread_rows.append(res)
        print(
            f"  threads={th:2d} -> train_time={res['train_time_s']:.3f}s | "
            f"val_acc={res['val_acc']*100:.2f}% | val_err={res['val_error']:.4f} | load={res['load_1m']}"
        )

    with open(os.path.join(args.out_dir, "thread_scaling.csv"), "w", newline="", encoding="utf-8") as f:
        cols = ["cpu_threads", "train_time_s", "val_acc", "val_error", "n_iter", "n_train_samples", "final_loss", "load_1m"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(thread_rows)

    best_th_row = min(thread_rows, key=lambda r: r["train_time_s"])
    best_th = int(best_th_row["cpu_threads"])
    print(f"\nFastest CPU thread count for baseline MLP: {best_th} threads ({best_th_row['train_time_s']:.3f}s)")

    print(f"\n=== Default MLP Data-Fraction Pilot (cpu_threads={best_th}) ===")
    frac_rows = []
    for frac in [0.25, 0.50, 0.75, 1.00]:
        res = run_worker(worker_py, args.data_npz, threads=best_th, data_fraction=frac, max_iter=args.max_iter)
        res["data_fraction"] = frac
        res["cpu_threads"] = best_th
        frac_rows.append(res)
        print(
            f"  frac={frac:.2f} (n={res['n_train_samples']:5d}) -> train_time={res['train_time_s']:.3f}s | "
            f"val_acc={res['val_acc']*100:.2f}% | val_err={res['val_error']:.4f}"
        )

    with open(os.path.join(args.out_dir, "data_fraction_pilot.csv"), "w", newline="", encoding="utf-8") as f:
        cols = ["data_fraction", "cpu_threads", "n_train_samples", "train_time_s", "val_acc", "val_error", "final_loss"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(frac_rows)

    summary = {
        "recommended_cpu_threads": best_th,
        "baseline_val_acc": best_th_row["val_acc"],
        "baseline_val_error": best_th_row["val_error"],
        "baseline_train_time_s": best_th_row["train_time_s"],
        "max_iter": args.max_iter,
    }
    with open(os.path.join(args.out_dir, "baseline_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved baseline_summary.json:", summary)


if __name__ == "__main__":
    main()
