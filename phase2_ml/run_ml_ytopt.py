"""Phase 2 driver: ytopt-libe HPO and Tradeoff tuning for Fashion-MNIST MLPClassifier.

Two clean modes:
  --mode hpo      : 5 ML hyperparameters (lr, batch_size, model_size, alpha, activation)
                    with fixed data_fraction=1.0 and fixed optimal cpu_threads.
                    Used for the controlled RF vs ET vs GBRT vs DUMMY comparison.
  --mode tradeoff : Adds data_fraction in [0.25, 0.50, 0.75, 1.00] and cpu_threads
                    in [1, 2, 4, 8, 10, 20] while minimizing validation error,
                    mapping the accuracy vs training-time Pareto frontier.

Strictly uses the 50k train / 10k validation split; the 10k test set is NEVER touched here.
"""

import argparse
import csv
import json
import multiprocessing
import os
import secrets
import subprocess
import sys
import time
import numpy as np

multiprocessing.set_start_method("fork", force=True)

import ConfigSpace as CS
import ConfigSpace.hyperparameters as CSH
from libensemble.libE import libE
from libensemble.alloc_funcs.start_only_persistent import (
    only_persistent_gens as alloc_f,
)
from libensemble.message_numbers import (
    STOP_TAG,
    PERSIS_STOP,
    FINISHED_PERSISTENT_GEN_TAG,
    EVAL_GEN_TAG,
)
from libensemble.tools import add_unique_random_streams
from libensemble.tools.persistent_support import PersistentSupport
from ytopt.search.optimizer import Optimizer

START_TIME = time.time()


def _scalar(val):
    if isinstance(val, np.ndarray):
        val = val.item() if val.size == 1 else val[0]
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8")
    if isinstance(val, np.generic):
        return val.item()
    return val


def build_ml_configspace(mode: str, seed: int, default_threads: int) -> CS.ConfigurationSpace:
    cs = CS.ConfigurationSpace(seed=seed)
    if mode == "hpo":
        # Refined empirically from Phase 2A tradeoff results:
        #   - lower lr bound 5e-5 gives headroom below 1e-4 where 90.09% optimum sat
        #   - upper lr bound 5e-3 avoids diverging-float OpenBLAS timeouts seen at ~8.9e-3
        #   - upper alpha bound 2e-2 gives headroom above 8.2e-3
        #   - batch_size >= 64 removes slow bs=32 outliers while keeping winning bs=64 & bs=256
        hps = [
            CSH.UniformFloatHyperparameter("p0", lower=5e-5, upper=5e-3, default_value=1e-3, log=True),
            CSH.OrdinalHyperparameter("p1", sequence=[64, 128, 256, 512], default_value=128),
            CSH.CategoricalHyperparameter("p2", choices=["64", "128", "256", "128_64", "256_128"], default_value="128"),
            CSH.UniformFloatHyperparameter("p3", lower=1e-5, upper=2e-2, default_value=1e-4, log=True),
            CSH.CategoricalHyperparameter("p4", choices=["relu", "tanh"], default_value="relu"),
        ]
    else:
        hps = [
            CSH.UniformFloatHyperparameter("p0", lower=1e-4, upper=1e-2, default_value=1e-3, log=True),
            CSH.OrdinalHyperparameter("p1", sequence=[32, 64, 128, 256, 512], default_value=128),
            CSH.CategoricalHyperparameter("p2", choices=["64", "128", "256", "128_64", "256_128"], default_value="128"),
            CSH.UniformFloatHyperparameter("p3", lower=1e-5, upper=1e-2, default_value=1e-4, log=True),
            CSH.CategoricalHyperparameter("p4", choices=["relu", "tanh"], default_value="relu"),
            CSH.OrdinalHyperparameter("p5", sequence=[0.25, 0.50, 0.75, 1.00], default_value=1.00),
            CSH.OrdinalHyperparameter("p6", sequence=[1, 2, 4, 8, 10, 20], default_value=default_threads),
        ]
    cs.add_hyperparameters(hps)
    return cs


def persistent_ytopt_ml(H, persis_info, gen_specs, libE_info):
    ps = PersistentSupport(libE_info, EVAL_GEN_TAG)
    user_specs = gen_specs["user"]
    ytoptimizer = user_specs["ytoptimizer"]
    num_sim_workers = user_specs["num_sim_workers"]
    param_fields = [spec[0] for spec in gen_specs["out"] if spec[0] != "gen_sec"]

    tag = None
    calc_in = None
    first_call = True

    while tag not in [STOP_TAG, PERSIS_STOP]:
        t_gen0 = time.perf_counter()
        if first_call:
            ytopt_points = ytoptimizer.ask_initial(n_points=num_sim_workers)
            first_call = False
        else:
            results = []
            for entry in calc_in:
                field_params = {f: _scalar(entry[f]) for f in param_fields}
                results.append((field_params, float(_scalar(entry["VAL_ERROR"]))))
            ytoptimizer.tell(results)
            ytopt_points = list(ytoptimizer.ask(n_points=len(calc_in)))[0]
        gen_sec = time.perf_counter() - t_gen0

        H_o = np.zeros(len(ytopt_points), dtype=gen_specs["out"])
        for i, entry in enumerate(ytopt_points):
            for key, value in entry.items():
                H_o[i][key] = value
            H_o[i]["gen_sec"] = round(gen_sec, 4)

        tag, Work, calc_in = ps.send_recv(H_o)

    return None, persis_info, FINISHED_PERSISTENT_GEN_TAG


def sim_ml(H, persis_info, sim_specs, libE_info):
    user = sim_specs["user"]
    point = {f: _scalar(H[f]) for f in sim_specs["in"]}

    lr = float(point["p0"])
    batch_size = int(point["p1"])
    model_size = str(point["p2"])
    alpha = float(point["p3"])
    activation = str(point["p4"])
    data_fraction = float(point["p5"]) if "p5" in point else 1.0
    cpu_threads = int(point["p6"]) if "p6" in point else int(user["cpu_threads"])

    env = os.environ.copy()
    for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"]:
        env[var] = str(cpu_threads)

    cmd = [
        sys.executable,
        user["worker_py"],
        "--data-npz", user["data_npz"],
        "--lr", repr(lr),
        "--batch-size", str(batch_size),
        "--model-size", model_size,
        "--alpha", repr(alpha),
        "--activation", activation,
        "--data-fraction", str(data_fraction),
        "--max-iter", str(user["max_iter"]),
        "--seed", str(user["train_seed"]),
    ]

    val_error = 1.0
    val_acc = 0.0
    train_time_s = 0.0
    n_iter = 0
    valid = 0

    try:
        proc = subprocess.run(
            cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.startswith("RESULT_JSON:"):
                    res = json.loads(line.split("RESULT_JSON:", 1)[1])
                    val_error = float(res["val_error"])
                    val_acc = float(res["val_acc"])
                    train_time_s = float(res["train_time_s"])
                    n_iter = int(res["n_iter"])
                    valid = int(res["valid"])
                    break
    except subprocess.TimeoutExpired:
        val_error = 1.0
        train_time_s = 120.0

    H_o = np.zeros(1, dtype=sim_specs["out"])
    H_o["VAL_ERROR"] = val_error
    H_o["val_acc"] = val_acc
    H_o["train_time_s"] = train_time_s
    H_o["n_iter"] = n_iter
    H_o["valid"] = valid
    H_o["elapsed_sec"] = round(time.time() - START_TIME, 3)
    H_o["load_1m"] = round(os.getloadavg()[0], 2)

    print(
        f"[ml-eval] lr={lr:.5f} bs={batch_size:3d} size={model_size:7s} alpha={alpha:.1e} "
        f"act={activation:4s} frac={data_fraction:.2f} th={cpu_threads:2d} "
        f"-> val_err={val_error:.4f} (acc={val_acc*100:.2f}%) time={train_time_s:.2f}s valid={valid}",
        flush=True,
    )
    return H_o, persis_info


def main():
    parser = argparse.ArgumentParser(description="Phase 2 Fashion-MNIST ytopt-libe runner")
    parser.add_argument("--mode", default="hpo", choices=["hpo", "tradeoff"])
    parser.add_argument("--learner", default="RF", choices=["RF", "ET", "GBRT", "DUMMY"])
    parser.add_argument("--max-evals", type=int, default=40)
    parser.add_argument("--ni", type=int, default=8)
    parser.add_argument("--kappa", type=float, default=1.96)
    parser.add_argument("--seed", type=int, default=101, help="Search random seed")
    parser.add_argument("--train-seed", type=int, default=42, help="Fixed model init seed during tuning")
    parser.add_argument("--max-iter", type=int, default=20)
    parser.add_argument("--cpu-threads", type=int, default=8, help="Fixed threads for hpo mode / default for tradeoff")
    parser.add_argument(
        "--data-npz",
        default=os.path.expanduser("~/BT2024121/proj/phase2_ml/data/fashion_mnist_splits.npz"),
    )
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    results_csv = os.path.join(args.out_dir, "results.csv")
    worker_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_mlp_worker.py")

    meta = {
        "args": vars(args),
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "start_load": os.getloadavg(),
    }
    with open(os.path.join(args.out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    nworkers = 2
    num_sim_workers = 1

    cs = build_ml_configspace(args.mode, seed=args.seed, default_threads=args.cpu_threads)
    ytoptimizer = Optimizer(
        num_workers=num_sim_workers,
        space=cs,
        learner=args.learner,
        liar_strategy="cl_max",
        acq_func="LCB",
        set_KAPPA=args.kappa,
        set_SEED=args.seed,
        set_NI=args.ni,
    )

    in_fields = ["p0", "p1", "p2", "p3", "p4"]
    gen_out = [
        ("p0", float, (1,)),
        ("p1", int, (1,)),
        ("p2", "<U12", (1,)),
        ("p3", float, (1,)),
        ("p4", "<U8", (1,)),
    ]
    if args.mode == "tradeoff":
        in_fields += ["p5", "p6"]
        gen_out += [("p5", float, (1,)), ("p6", int, (1,))]
    gen_out.append(("gen_sec", float))

    sim_specs = {
        "sim_f": sim_ml,
        "in": in_fields,
        "out": [
            ("VAL_ERROR", float),
            ("val_acc", float),
            ("train_time_s", float),
            ("n_iter", int),
            ("valid", int),
            ("elapsed_sec", float),
            ("load_1m", float),
        ],
        "user": {
            "worker_py": worker_py,
            "data_npz": args.data_npz,
            "max_iter": args.max_iter,
            "train_seed": args.train_seed,
            "cpu_threads": args.cpu_threads,
        },
    }

    gen_specs = {
        "gen_f": persistent_ytopt_ml,
        "out": gen_out,
        "persis_in": in_fields + ["VAL_ERROR", "val_acc", "train_time_s", "n_iter", "valid", "elapsed_sec", "load_1m"],
        "user": {
            "ytoptimizer": ytoptimizer,
            "num_sim_workers": num_sim_workers,
        },
    }

    alloc_specs = {"alloc_f": alloc_f, "user": {"async_return": True}}
    libE_specs = {
        "comms": "local",
        "nworkers": nworkers,
        "use_worker_dirs": False,
        "ensemble_dir_path": os.path.join("/tmp", "libe_ml_" + secrets.token_hex(4)),
    }

    exit_criteria = {"sim_max": args.max_evals}
    persis_info = add_unique_random_streams({}, nworkers + 1)

    print(
        f"Starting Phase 2 ML search: mode={args.mode}, learner={args.learner}, "
        f"seed={args.seed}, max_evals={args.max_evals}, ni={args.ni}, threads={args.cpu_threads}",
        flush=True,
    )
    H, persis_info, flag = libE(
        sim_specs,
        gen_specs,
        exit_criteria,
        persis_info,
        alloc_specs=alloc_specs,
        libE_specs=libE_specs,
    )

    done = H[H["sim_ended"]]
    cols = in_fields + ["VAL_ERROR", "val_acc", "train_time_s", "n_iter", "valid", "elapsed_sec", "load_1m", "gen_sec"]
    with open(results_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["eval_id"] + cols)
        for idx, row in enumerate(done, start=1):
            writer.writerow([idx] + [_scalar(row[c]) for c in cols])

    meta["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["end_load"] = os.getloadavg()
    meta["wall_sec"] = round(time.time() - START_TIME, 2)
    meta["n_completed"] = int(len(done))
    with open(os.path.join(args.out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    valid_done = done[done["valid"] == 1]
    if len(valid_done) > 0:
        best = valid_done[int(np.argmin(valid_done["VAL_ERROR"]))]
        print(
            f"\nBest valid ({len(valid_done)}/{len(done)}): val_err={_scalar(best['VAL_ERROR']):.4f} "
            f"(val_acc={_scalar(best['val_acc'])*100:.2f}%) time={_scalar(best['train_time_s']):.2f}s | "
            f"lr={_scalar(best['p0']):.5f} bs={_scalar(best['p1'])} size={_scalar(best['p2'])} "
            f"alpha={_scalar(best['p3']):.2e} act={_scalar(best['p4'])}"
        )
    print(f"Saved {len(done)} rows to {results_csv} in {meta['wall_sec']}s")


if __name__ == "__main__":
    main()
