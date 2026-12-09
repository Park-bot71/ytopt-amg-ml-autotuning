"""Phase 1 driver: Scaled single-node AMG 1.2 autotuning using ytopt-libe.

Matches the paper's 7-parameter AMG search space (arXiv:2303.16245, Table III):
  - 4 OpenMP system parameters: OMP_NUM_THREADS, OMP_PLACES, OMP_PROC_BIND, OMP_SCHEDULE
  - 3 application code pragmas: #pragma unroll(3), #pragma omp parallel for, #pragma unroll(6)
Uses Bayesian optimization with Random Forest (RF) surrogate and LCB (kappa=1.96),
and runs libEnsemble with --comms local --nworkers 2 (1 generator + 1 sim worker)
so only one multi-threaded AMG binary executes on master's 20 cores at a time.
"""

import argparse
import csv
import json
import multiprocessing
import os
import secrets
import time
import numpy as np

multiprocessing.set_start_method("fork", force=True)

import ConfigSpace as CS
import ConfigSpace.hyperparameters as CSH
from libensemble.libE import libE
from libensemble.alloc_funcs.start_only_persistent import (
    only_persistent_gens as alloc_f,
)
from libensemble.tools import add_unique_random_streams
from ytopt.search.optimizer import Optimizer

from amg_eval import evaluate_amg_config
from ytopt_asktell import persistent_ytopt

START_TIME = time.time()


def build_amg_configspace(seed: int = 1234) -> CS.ConfigurationSpace:
    """Define AMG's 7-parameter ConfigSpace adapted to master's 20 physical cores."""
    cs = CS.ConfigurationSpace(seed=seed)
    p0 = CSH.OrdinalHyperparameter(
        name="p0",
        sequence=[2, 4, 6, 8, 10, 12, 16, 20],
        default_value=20,
    )
    p1 = CSH.CategoricalHyperparameter(
        name="p1",
        choices=["cores", "threads", "sockets"],
        default_value="cores",
    )
    p2 = CSH.CategoricalHyperparameter(
        name="p2",
        choices=["#pragma unroll(3)", "#pragma unroll", " "],
        default_value=" ",
    )
    p3 = CSH.CategoricalHyperparameter(
        name="p3",
        choices=["#pragma omp parallel for", " "],
        default_value=" ",
    )
    p4 = CSH.CategoricalHyperparameter(
        name="p4",
        choices=["#pragma unroll(6)", "#pragma unroll", " "],
        default_value=" ",
    )
    p5 = CSH.CategoricalHyperparameter(
        name="p5",
        choices=["close", "spread", "master"],
        default_value="close",
    )
    p6 = CSH.CategoricalHyperparameter(
        name="p6",
        choices=["static", "dynamic", "auto"],
        default_value="static",
    )
    cs.add_hyperparameters([p0, p1, p2, p3, p4, p5, p6])
    return cs


def sim_amg(H, persis_info, sim_specs, libE_info):
    """libEnsemble simulator function evaluating one AMG parameter configuration."""
    user = sim_specs["user"]
    point = {}
    for field in sim_specs["in"]:
        val = np.squeeze(H[field])
        if isinstance(val, np.ndarray):
            val = val.item()
        if isinstance(val, (bytes, np.bytes_)):
            val = val.decode("utf-8")
        point[field] = val

    res = evaluate_amg_config(
        params=point,
        amg_build_dir=user["amg_build_dir"],
        mold_path=user["mold_path"],
        grid_n=user["grid_n"],
        repeats=user["repeats"],
        compiler=user["compiler"],
        omp_flag=user["omp_flag"],
    )

    load_1m = os.getloadavg()[0]
    H_o = np.zeros(1, dtype=sim_specs["out"])
    H_o["RUNTIME"] = res["median_runtime"]
    H_o["min_runtime"] = res["min_runtime"]
    H_o["max_residual"] = res["max_residual"]
    H_o["valid"] = res["valid"]
    H_o["compile_sec"] = round(res["compile_sec"], 4)
    H_o["elapsed_sec"] = round(time.time() - START_TIME, 3)
    H_o["load_1m"] = round(load_1m, 2)

    print(
        f"[eval] p0={point['p0']} p1={point['p1']} p5={point['p5']} p6={point['p6']} "
        f"p2={repr(point['p2'])} p3={repr(point['p3'])} p4={repr(point['p4'])} "
        f"-> median={res['median_runtime']:.3f}s min={res['min_runtime']:.3f}s "
        f"res={res['max_residual']:.2e} valid={res['valid']} compile={res['compile_sec']:.2f}s",
        flush=True,
    )
    return H_o, persis_info


def main():
    parser = argparse.ArgumentParser(description="Phase 1 AMG ytopt-libe autotuner")
    parser.add_argument("--learner", default="RF", choices=["RF", "ET", "GBRT", "DUMMY"])
    parser.add_argument("--max-evals", type=int, default=40)
    parser.add_argument("--ni", type=int, default=8, help="Initial random points before surrogate")
    parser.add_argument("--kappa", type=float, default=1.96, help="LCB exploration weight (Eq. 1)")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--grid-n", type=int, default=100, help="3D Laplace grid per side (-n N N N)")
    parser.add_argument("--repeats", type=int, default=3, help="Repeats per eval (median taken)")
    parser.add_argument("--compiler", default="mpiicc")
    parser.add_argument("--omp-flag", default="-qopenmp")
    parser.add_argument(
        "--amg-build-dir",
        default=os.path.expanduser("~/BT2024121/proj/phase1_amg/amg_build"),
    )
    parser.add_argument(
        "--out-dir",
        default=os.path.expanduser("~/BT2024121/proj/phase1_amg/search_rf"),
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    mold_path = os.path.join(args.amg_build_dir, "autotuning", "mmp.c")
    results_csv = os.path.join(args.out_dir, "results.csv")
    if os.path.exists(results_csv):
        os.remove(results_csv)

    meta = {
        "args": vars(args),
        "mold_path": mold_path,
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "start_load": os.getloadavg(),
    }
    with open(os.path.join(args.out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # nworkers=2 -> 1 persistent ytopt generator + 1 AMG sim worker (no core contention)
    nworkers = 2
    num_sim_workers = 1

    cs = build_amg_configspace(seed=args.seed)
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

    sim_specs = {
        "sim_f": sim_amg,
        "in": ["p0", "p1", "p2", "p3", "p4", "p5", "p6"],
        "out": [
            ("RUNTIME", float),
            ("min_runtime", float),
            ("max_residual", float),
            ("valid", int),
            ("compile_sec", float),
            ("elapsed_sec", float),
            ("load_1m", float),
        ],
        "user": {
            "amg_build_dir": args.amg_build_dir,
            "mold_path": mold_path,
            "grid_n": args.grid_n,
            "repeats": args.repeats,
            "compiler": args.compiler,
            "omp_flag": args.omp_flag,
        },
    }

    gen_specs = {
        "gen_f": persistent_ytopt,
        "out": [
            ("p0", int, (1,)),
            ("p1", "<U10", (1,)),
            ("p2", "<U20", (1,)),
            ("p3", "<U28", (1,)),
            ("p4", "<U20", (1,)),
            ("p5", "<U10", (1,)),
            ("p6", "<U10", (1,)),
            ("gen_sec", float),
        ],
        "persis_in": sim_specs["in"]
        + ["RUNTIME", "min_runtime", "max_residual", "valid", "compile_sec", "elapsed_sec", "load_1m"],
        "user": {
            "ytoptimizer": ytoptimizer,
            "num_sim_workers": num_sim_workers,
            "results_csv": results_csv,
        },
    }

    alloc_specs = {
        "alloc_f": alloc_f,
        "user": {"async_return": True},
    }

    libE_specs = {
        "comms": "local",
        "nworkers": nworkers,
        "use_worker_dirs": False,
        "ensemble_dir_path": os.path.join("/tmp", "libe_amg_" + secrets.token_hex(4)),
    }

    exit_criteria = {"sim_max": args.max_evals}
    persis_info = add_unique_random_streams({}, nworkers + 1)

    print(
        f"Starting AMG ytopt-libe search: learner={args.learner}, max_evals={args.max_evals}, "
        f"ni={args.ni}, kappa={args.kappa}, repeats={args.repeats}, grid_n={args.grid_n}",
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

    # Save ALL completed evaluations from libEnsemble's authoritative History array H
    def _sc(val):
        if isinstance(val, np.ndarray):
            val = val.item() if val.size == 1 else val[0]
        if isinstance(val, (bytes, np.bytes_)):
            return val.decode("utf-8")
        if isinstance(val, np.generic):
            return val.item()
        return val

    done = H[H["sim_ended"]]
    cols = [
        "p0", "p1", "p2", "p3", "p4", "p5", "p6",
        "RUNTIME", "min_runtime", "max_residual", "valid",
        "compile_sec", "elapsed_sec", "load_1m", "gen_sec",
    ]
    with open(results_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["eval_id"] + cols)
        for idx, row in enumerate(done, start=1):
            writer.writerow([idx] + [_sc(row[c]) for c in cols])

    meta["end_time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta["end_load"] = os.getloadavg()
    meta["wall_sec"] = round(time.time() - START_TIME, 2)
    meta["n_completed"] = int(len(done))
    with open(os.path.join(args.out_dir, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    valid_done = done[done["valid"] == 1]
    if len(valid_done) > 0:
        best_i = int(np.argmin(valid_done["RUNTIME"]))
        best = valid_done[best_i]
        print(
            f"\nBest valid config ({len(valid_done)}/{len(done)} valid): "
            f"RUNTIME={_sc(best['RUNTIME']):.3f}s | p0={_sc(best['p0'])}, p1={_sc(best['p1'])}, "
            f"p2={repr(_sc(best['p2']))}, p3={repr(_sc(best['p3']))}, p4={repr(_sc(best['p4']))}, "
            f"p5={_sc(best['p5'])}, p6={_sc(best['p6'])}"
        )
    print(f"Completed in {meta['wall_sec']}s. Saved {len(done)} rows to {results_csv}")


if __name__ == "__main__":
    main()
