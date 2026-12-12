"""One run of one algorithm, and a parallel map over many runs that can be
stopped early."""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import time

import numpy as np

from .baselines import binning_ucb_bins, binning_ucb_kernel, uniform_kernel
from .environment import environment_parameters
from .mdbe import D_BLOCKS, D_EVICTIONS, D_REPLAYS, D_RESTARTS, mdbe_kernel
from .rng import EXPERIMENT, TUNING, run_seeds

ALGORITHMS = ("MDBE", "BinningUCB", "Uniform")
UCB_C = 1.0                                     # BinningUCB default of Nguyen et al.
C0_PROVEN = 3.0 + 7.0 * (math.e - 1.0) * math.sqrt(2.0)   # constant of the MDBE analysis


def checkpoints(T: int, n: int = 200) -> np.ndarray:
    """Rounds at which cumulative regret is recorded (evenly spaced, ending at T)."""
    return np.unique(np.linspace(T / n, T, n).round().astype(np.int64))


def run_one(task: dict) -> dict:
    """Run one (algorithm, horizon, trial).  ``task`` keys: algo, T, trial, seed,
    purpose ('experiment' or 'tuning'), c0 (MDBE only), stop_at_restart,
    record (store the cumulative-regret trajectory)."""
    algo, T, trial = task["algo"], int(task["T"]), int(task["trial"])
    purpose = EXPERIMENT if task["purpose"] == "experiment" else TUNING
    s_env, s_build, s_pol, s_sch = run_seeds(task["seed"], purpose, T, trial)
    a_env, centre, amp, cycles = environment_parameters(purpose == TUNING, s_build)
    ck = checkpoints(T) if task.get("record") else np.array([T], dtype=np.int64)
    t0 = time.perf_counter()
    row = {"algo": algo, "T": T, "trial": trial, "c0": task.get("c0", ""),
           "restarts": 0, "first_restart": -1, "evictions": 0, "replays": 0, "blocks": 0}
    if algo == "MDBE":
        reg, unif, diag, first = mdbe_kernel(
            T, float(task["c0"]), a_env, centre, amp, cycles,
            np.uint64(s_env), np.uint64(s_pol), np.uint64(s_sch), ck,
            bool(task.get("stop_at_restart", False)), np.zeros(0), np.zeros(0, np.int64))
        row.update(restarts=int(diag[D_RESTARTS]), first_restart=int(first),
                   evictions=int(diag[D_EVICTIONS]), replays=int(diag[D_REPLAYS]),
                   blocks=int(diag[D_BLOCKS]))
    elif algo == "BinningUCB":
        reg, unif = binning_ucb_kernel(T, UCB_C, binning_ucb_bins(T), a_env, centre, amp,
                                       cycles, np.uint64(s_env), ck)
    elif algo == "Uniform":
        reg, unif = uniform_kernel(T, a_env, centre, amp, cycles, np.uint64(s_env),
                                   np.uint64(s_pol), ck)
    else:
        raise ValueError(algo)
    row.update(final_regret=float(reg[-1]), uniform_expected_regret=float(unif[-1]),
               peak_centre=centre, seconds=round(time.perf_counter() - t0, 3))
    if task.get("record"):
        row["trajectory"] = (ck.tolist(), reg.tolist())
    return row


def _run_indexed(item):
    i, task = item
    return i, run_one(task)


def default_workers() -> int:
    return max(1, (os.cpu_count() or 2) - 1)


def run_parallel(tasks: list[dict], workers: int, log=print, stop=None, order=None):
    """Run ``tasks`` on ``workers`` processes and return the result rows in task order.

    Tasks are dispatched in ``order`` (default: most expensive first).  If
    ``stop`` is given, it is called with each finished row; as soon as it
    returns True, every task still running is killed, the tasks not yet
    started are dropped, and their entries in the returned list are None.
    Each row depends only on its task, never on the number of workers.
    """
    if order is None:
        order = sorted(range(len(tasks)), key=lambda i: -_cost(tasks[i]))
    out = [None] * len(tasks)
    t0 = time.perf_counter()
    every = max(1, len(tasks) // 20)

    def done(k, i, row):
        out[i] = row
        if log is not None and (k == len(tasks) or k % every == 0):
            log(f"  {k}/{len(tasks)} runs done ({time.perf_counter() - t0:.0f} s)")
        return stop is not None and stop(row)

    if workers <= 1 or len(tasks) <= 1:
        for k, i in enumerate(order, 1):
            if done(k, i, run_one(tasks[i])):
                break
        return out
    ctx = mp.get_context("spawn")
    # leaving the with-block calls Pool.terminate(), which kills runs still in progress
    with ctx.Pool(processes=min(workers, len(tasks))) as pool:
        items = [(i, tasks[i]) for i in order]
        for k, (i, row) in enumerate(pool.imap_unordered(_run_indexed, items, chunksize=1), 1):
            if done(k, i, row):
                break
    return out


def _cost(task: dict) -> float:
    T = float(task["T"])
    return T ** 1.6 if task["algo"] == "MDBE" else T / 50.0
