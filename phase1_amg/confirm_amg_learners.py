"""5-repeat interleaved confirmation comparing AMG baselines (20t, 10t) and all 4 learners (RF, ET, GBRT, DUMMY)."""

import argparse
import csv
import json
import os
import statistics
import tempfile
import pandas as pd

from amg_eval import compile_amg_variant, run_amg_binary, substitute_code_mold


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
    parser = argparse.ArgumentParser(description="5-run interleaved confirmation for all 4 AMG learners")
    parser.add_argument("--phase1-dir", default=os.path.expanduser("~/BT2024121/proj/phase1_amg"))
    parser.add_argument("--amg-build-dir", default=os.path.expanduser("~/BT2024121/proj/phase1_amg/amg_build"))
    parser.add_argument("--out-dir", default=os.path.expanduser("~/BT2024121/proj/phase1_amg/confirm_all"))
    parser.add_argument("--grid-n", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--compiler", default="mpiicc")
    parser.add_argument("--omp-flag", default="-qopenmp")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    orig_bin = os.path.join(args.amg_build_dir, "test", "amg2013")
    mold_path = os.path.join(args.amg_build_dir, "autotuning", "mmp.c")

    learner_winners = {}
    for lrn in ["RF", "ET", "GBRT", "DUMMY"]:
        csv_path = os.path.join(args.phase1_dir, f"search_{lrn.lower()}", "results.csv")
        if not os.path.exists(csv_path):
            print(f"Warning: missing {csv_path}, skipping {lrn}")
            continue
        df = pd.read_csv(csv_path, keep_default_na=False)
        vdf = df[df["valid"].astype(int) == 1].copy()
        vdf["RUNTIME"] = vdf["RUNTIME"].astype(float)
        best = vdf.loc[vdf["RUNTIME"].idxmin()]
        params = {f"p{i}": str(best[f"p{i}"]) for i in range(7)}
        learner_winners[lrn] = {
            "params": params,
            "search_median_s": float(best["RUNTIME"]),
            "eval_id": int(best["eval_id"]),
        }
        print(f"Winner {lrn:5s} (eval {int(best['eval_id']):2d}, {float(best['RUNTIME']):.3f}s): {params}")

    with tempfile.TemporaryDirectory(prefix="amg_confirm_all_", dir="/tmp") as tmpdir:
        run_specs = [
            ("baseline_20t", orig_bin, 20, None, None, None),
            ("baseline_10t", orig_bin, 10, None, None, None),
        ]
        for lrn, info in learner_winners.items():
            c_file = os.path.join(tmpdir, f"win_{lrn.lower()}.c")
            b_file = os.path.join(tmpdir, f"win_{lrn.lower()}_bin")
            p = info["params"]
            substitute_code_mold(mold_path, c_file, p)
            ok, csec, err = compile_amg_variant(
                args.amg_build_dir, c_file, b_file, compiler=args.compiler, omp_flag=args.omp_flag
            )
            if not ok:
                raise RuntimeError(f"Compile failed for {lrn}: {err}")
            print(f"Compiled {lrn} winner in {csec:.2f}s")
            run_specs.append((lrn, b_file, int(p["p0"]), p["p1"], p["p5"], p["p6"]))

        records = {spec[0]: ([], []) for spec in run_specs}
        rows = []
        print(f"\nRunning {args.repeats} interleaved rounds across {len(run_specs)} configurations...")
        for r in range(1, args.repeats + 1):
            for label, bpath, th, pl, pb, sch in run_specs:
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
                rows.append({
                    "repeat": r,
                    "config": label,
                    "runtime_s": rt,
                    "residual": res,
                    "load_1m": round(os.getloadavg()[0], 2),
                })
                print(f"  round {r} | {label:12s} | {rt:.3f}s | res={res:.2e}")

    summaries = {k: summarize(k, v[0], v[1]) for k, v in records.items()}
    report = {"winners": learner_winners, "summaries": summaries}

    with open(os.path.join(args.out_dir, "amg_4learners_confirm_runs.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["repeat", "config", "runtime_s", "residual", "load_1m"])
        w.writeheader()
        w.writerows(rows)

    with open(os.path.join(args.out_dir, "amg_4learners_confirm.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== AMG 4-LEARNER INTERLEAVED CONFIRMATION SUMMARY ===")
    for k, s in summaries.items():
        print(
            f"{k:12s}: min={s['min_s']:.3f}s | median={s['median_s']:.3f}s | "
            f"mean={s['mean_s']:.3f} +/- {s['std_s']:.3f}s | max_res={s['max_residual']:.2e}"
        )


if __name__ == "__main__":
    main()
