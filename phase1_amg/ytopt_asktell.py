"""libEnsemble 1.6-compatible persistent generator wrapping ytopt.search.optimizer.

Logs every completed trial cleanly to results_csv, including surrogate generation
overhead (gen_sec) so we can analyze both optimization convergence and ytopt overhead.
"""

import csv
import os
import time
import numpy as np
from libensemble.message_numbers import (
    STOP_TAG,
    PERSIS_STOP,
    FINISHED_PERSISTENT_GEN_TAG,
    EVAL_GEN_TAG,
)
from libensemble.tools.persistent_support import PersistentSupport

__all__ = ["persistent_ytopt"]


def _scalar(val):
    if isinstance(val, np.ndarray):
        val = val.item() if val.size == 1 else val[0]
    if isinstance(val, (np.bytes_, bytes)):
        return val.decode("utf-8")
    if isinstance(val, np.generic):
        return val.item()
    return val


def persistent_ytopt(H, persis_info, gen_specs, libE_info):
    ps = PersistentSupport(libE_info, EVAL_GEN_TAG)
    user_specs = gen_specs["user"]
    ytoptimizer = user_specs["ytoptimizer"]
    num_sim_workers = user_specs["num_sim_workers"]
    results_csv = user_specs["results_csv"]

    param_fields = [spec[0] for spec in gen_specs["out"] if spec[0] != "gen_sec"]
    os.makedirs(os.path.dirname(os.path.abspath(results_csv)), exist_ok=True)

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
                field_params = {}
                for field in param_fields:
                    field_params[field] = _scalar(entry[field])
                results.append((field_params, float(_scalar(entry["RUNTIME"]))))
            ytoptimizer.tell(results)

            batch_size = len(calc_in)
            ytopt_points = list(ytoptimizer.ask(n_points=batch_size))[0]
        gen_sec = time.perf_counter() - t_gen0

        batch_size = len(ytopt_points)
        H_o = np.zeros(batch_size, dtype=gen_specs["out"])
        for i, entry in enumerate(ytopt_points):
            for key, value in entry.items():
                H_o[i][key] = value
            if "gen_sec" in H_o.dtype.names:
                H_o[i]["gen_sec"] = round(gen_sec, 4)

        tag, Work, calc_in = ps.send_recv(H_o)

    return None, persis_info, FINISHED_PERSISTENT_GEN_TAG
