"""AMG 1.2 evaluation wrapper for ytopt-libe on master (CentOS 7, Intel mpiicc).

Fixes two bugs discovered in upstream ytopt/Benchmarks/ECP-Apps/AMG/Summit:
  1. Exports OMP_NUM_THREADS, OMP_PLACES, OMP_PROC_BIND, OMP_SCHEDULE in the
     subprocess environment BEFORE launching mpirun (so OpenMP runtime reads them
     at startup rather than relying on setenv() inside main()).
  2. Verifies exit code == 0 AND Final Relative Residual Norm < 1e-6 on every run;
     failed/invalid runs receive a penalty instead of silently returning 1.0 s.
"""

import os
import re
import subprocess
import tempfile
import time
import statistics

RESIDUAL_LIMIT = 1e-6
PENALTY_RUNTIME = 999.0


def substitute_code_mold(mold_path: str, out_c_path: str, params: dict) -> None:
    """Replace #P0..#P6 markers in mmp.c with parameter values."""
    with open(mold_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    # Map uppercase markers (#P0..#P6) to string values
    replacements = {f"#{k.upper()}": str(v) for k, v in params.items()}

    with open(out_c_path, "w", encoding="utf-8") as f:
        for line in lines:
            mod = line
            for marker, val in replacements.items():
                if marker in mod:
                    mod = mod.replace(marker, val)
            f.write(mod)


def parse_amg_output(text: str):
    """Extract (runtime_sec, residual_norm, iterations) from AMG stdout."""
    rt_match = re.search(r"Runtime\(seconds\):\s*([0-9eE.+\-]+)", text)
    res_match = re.search(r"Final Relative Residual Norm\s*=\s*([0-9eE.+\-]+)", text)
    it_match = re.search(r"Iterations\s*=\s*(\d+)", text)

    runtime = float(rt_match.group(1)) if rt_match else None
    residual = float(res_match.group(1)) if res_match else None
    iters = int(it_match.group(1)) if it_match else None
    return runtime, residual, iters


def compile_amg_variant(
    amg_build_dir: str,
    c_file: str,
    bin_file: str,
    compiler: str = "mpiicc",
    omp_flag: str = "-qopenmp",
    timeout_s: int = 60,
):
    """Compile a single substituted mmp.c file against prebuilt HYPRE static libs."""
    inc_dirs = [
        amg_build_dir,
        os.path.join(amg_build_dir, "utilities"),
        os.path.join(amg_build_dir, "struct_mv"),
        os.path.join(amg_build_dir, "sstruct_mv"),
        os.path.join(amg_build_dir, "IJ_mv"),
        os.path.join(amg_build_dir, "seq_mv"),
        os.path.join(amg_build_dir, "parcsr_mv"),
        os.path.join(amg_build_dir, "parcsr_ls"),
        os.path.join(amg_build_dir, "krylov"),
    ]
    lib_dirs = [
        os.path.join(amg_build_dir, d)
        for d in [
            "parcsr_ls",
            "parcsr_mv",
            "IJ_mv",
            "seq_mv",
            "sstruct_mv",
            "struct_mv",
            "krylov",
            "utilities",
        ]
    ]
    libs = [
        "-lparcsr_ls",
        "-lparcsr_mv",
        "-lseq_mv",
        "-lsstruct_mv",
        "-lIJ_mv",
        "-lHYPRE_struct_mv",
        "-lkrylov",
        "-lHYPRE_utilities",
        "-lm",
        omp_flag,
    ]

    cmd = (
        [
            compiler,
            "-O3",
            omp_flag,
            "-DTIMER_USE_MPI",
            "-DHYPRE_USING_OPENMP",
            "-DHYPRE_LONG_LONG",
            "-DHYPRE_NO_GLOBAL_PARTITION",
            "-DHYPRE_USING_PERSISTENT_COMM",
            "-DHYPRE_HOPSCOTCH",
            "-DHYPRE_BIGINT",
            "-DHYPRE_TIMING",
        ]
        + [f"-I{d}" for d in inc_dirs]
        + ["-o", bin_file, c_file]
        + [f"-L{d}" for d in lib_dirs]
        + libs
    )

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout_s
    )
    compile_sec = time.perf_counter() - t0
    return proc.returncode == 0, compile_sec, proc.stderr


def run_amg_binary(
    bin_file: str,
    omp_threads: int,
    omp_places: str = None,
    omp_proc_bind: str = None,
    omp_schedule: str = None,
    grid_n: int = 100,
    repeats: int = 3,
    timeout_s: int = 60,
):
    """Run an AMG binary `repeats` times with explicit pre-launch OpenMP env vars."""
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)

    for var, val in [
        ("OMP_PLACES", omp_places),
        ("OMP_PROC_BIND", omp_proc_bind),
        ("OMP_SCHEDULE", omp_schedule),
    ]:
        if val is None or str(val).strip() == "":
            env.pop(var, None)
        else:
            env[var] = str(val).strip()

    cmd = [
        "mpirun",
        "-n",
        "1",
        bin_file,
        "-laplace",
        "-n",
        str(grid_n),
        str(grid_n),
        str(grid_n),
        "-P",
        "1",
        "1",
        "1",
    ]

    runtimes = []
    residuals = []
    iters_list = []

    for _ in range(repeats):
        try:
            proc = subprocess.run(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "valid": 0,
                "median_runtime": PENALTY_RUNTIME,
                "min_runtime": PENALTY_RUNTIME,
                "max_residual": 1.0,
                "runtimes": [],
                "error": "timeout",
            }

        if proc.returncode != 0:
            return {
                "valid": 0,
                "median_runtime": PENALTY_RUNTIME,
                "min_runtime": PENALTY_RUNTIME,
                "max_residual": 1.0,
                "runtimes": [],
                "error": f"rc={proc.returncode}",
            }

        rt, res, iters = parse_amg_output(proc.stdout)
        if rt is None or res is None or rt <= 0.0 or res >= RESIDUAL_LIMIT:
            return {
                "valid": 0,
                "median_runtime": PENALTY_RUNTIME,
                "min_runtime": PENALTY_RUNTIME,
                "max_residual": res if res is not None else 1.0,
                "runtimes": runtimes,
                "error": f"invalid_output rt={rt} res={res}",
            }

        runtimes.append(rt)
        residuals.append(res)
        iters_list.append(iters)

    return {
        "valid": 1,
        "median_runtime": float(statistics.median(runtimes)),
        "min_runtime": float(min(runtimes)),
        "max_residual": float(max(residuals)),
        "runtimes": runtimes,
        "iters": iters_list,
        "error": "",
    }


def evaluate_amg_config(
    params: dict,
    amg_build_dir: str,
    mold_path: str,
    grid_n: int = 100,
    repeats: int = 3,
    compiler: str = "mpiicc",
    omp_flag: str = "-qopenmp",
):
    """Generate, compile, verify, time, and clean up one AMG configuration."""
    with tempfile.TemporaryDirectory(prefix="amg_eval_", dir="/tmp") as tmpdir:
        c_file = os.path.join(tmpdir, "variant.c")
        bin_file = os.path.join(tmpdir, "variant_bin")

        substitute_code_mold(mold_path, c_file, params)
        ok, compile_sec, stderr = compile_amg_variant(
            amg_build_dir, c_file, bin_file, compiler=compiler, omp_flag=omp_flag
        )
        if not ok:
            return {
                "valid": 0,
                "median_runtime": PENALTY_RUNTIME,
                "min_runtime": PENALTY_RUNTIME,
                "max_residual": 1.0,
                "compile_sec": compile_sec,
                "runtimes": [],
                "error": f"compile_failed: {stderr[:200]}",
            }

        res = run_amg_binary(
            bin_file=bin_file,
            omp_threads=int(params["p0"]),
            omp_places=str(params["p1"]),
            omp_proc_bind=str(params["p5"]),
            omp_schedule=str(params["p6"]),
            grid_n=grid_n,
            repeats=repeats,
        )
        res["compile_sec"] = compile_sec
        return res
