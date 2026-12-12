"""Tuning of MDBE's constant c0 on stationary quadratic peaks.

On a stationary peak every restart of MDBE is a false alarm.  For a candidate
c0, ``n`` tuning runs are made at horizon T (run i has its own peak location,
drawn uniformly from [0.1, 0.9]); c0 *passes* if fewer than ``target * n``
runs restart, i.e. if at most

    k_max = ceil(target * n) - 1

runs restart.  For target = 0.1 and n = 10, k_max = 0: c0 passes if and only
if no run restarts.  The selected c0 is the smallest passing value on the grid
{precision * k : k integer} inside [lo, hi].

Two shortcuts make an evaluation cheap without changing its outcome:

* a run stops at its first restart (whether a run restarts is all that
  matters), and
* the evaluation stops as soon as k_max + 1 runs have restarted: c0 has then
  failed whatever the remaining runs do, so they are killed or never started.

A failing evaluation therefore reports only that more than k_max runs
restarted, which keeps every output independent of the number of workers.
A passing evaluation completes all n runs, and each of them that does not
restart goes through all T rounds; this is the expensive part.

Two search orders are available.  Both assume that passing is monotone in
c0: a larger c0 raises the eviction threshold, so restarts should become
rarer, although this is not guaranteed run by run, since an eviction changes
the rest of a run.  When passing is monotone, both return the same grid value.

* ``scan`` (default): c0 = lo, lo + precision, ...  in increasing order,
  stopping at the first pass.  Every value below the answer fails, which is
  cheap, and exactly one passing evaluation is made.
* ``bisect``: bisection on the grid between lo and hi.  It needs about
  log2((hi - lo) / precision) evaluations instead of (answer - lo) / precision,
  but about half of them pass, and each passing evaluation costs n full runs.

Runs use the seeds of (seed, 'tuning', T, trial), which do not depend on c0:
every candidate c0 sees the same peak locations and the same random numbers.
"""
from __future__ import annotations

import math
import time

from .runs import C0_PROVEN, run_parallel


def max_restarts(target: float, n: int) -> int:
    """Largest number k of restarted runs with k / n < target."""
    return max(0, math.ceil(round(target * n, 9)) - 1)


def evaluate(c0: float, T: int, n: int, seed: int, k_max: int, workers: int) -> dict:
    """Tuning runs for one c0, stopped as soon as more than k_max runs restart."""
    tasks = [{"algo": "MDBE", "T": T, "trial": i, "seed": seed, "purpose": "tuning",
              "c0": c0, "stop_at_restart": True} for i in range(n)]
    hits = [0]

    def stop(row):
        hits[0] += row["restarts"] > 0
        return hits[0] > k_max

    t0 = time.perf_counter()
    rows = run_parallel(tasks, workers, log=None, stop=stop, order=list(range(n)))
    passed = hits[0] <= k_max
    return {"c0": c0, "runs": n,
            # exact count if c0 passed (all runs finished); otherwise only "> k_max"
            "runs_with_restart": sum(r["restarts"] > 0 for r in rows) if passed else f">{k_max}",
            "passed": passed,
            "seconds": round(time.perf_counter() - t0, 1)}


def search_c0(T: int, n: int, seed: int, target: float, lo: float, hi: float,
              precision: float, method: str, workers: int, log) -> tuple[float | None, list[dict]]:
    """Smallest passing c0 on the grid precision * k in [lo, hi].

    Returns (c0, rows), with c0 = None if no grid value up to hi passes.
    """
    k_max = max_restarts(target, n)
    k_lo = math.ceil(round(lo / precision, 9))
    k_hi = math.floor(round(hi / precision, 9))
    if k_lo > k_hi:
        raise ValueError("the c0 range contains no grid point")
    value = lambda k: round(k * precision, 10)
    log(f"[tune] stationary peaks, T = {T}, {n} runs per c0; c0 passes if at most "
        f"{k_max} of {n} runs restart (false-restart probability < {target:g}); "
        f"{method} over c0 = {value(k_lo):g}, {value(k_lo + 1):g}, ..., {value(k_hi):g}")
    rows, cache = [], {}

    def passes(k):
        if k not in cache:
            r = evaluate(value(k), T, n, seed, k_max, workers)
            r["step"] = len(rows) + 1
            rows.append(r)
            cache[k] = r["passed"]
            log(f"[tune] c0 = {r['c0']:<6g} {'pass' if r['passed'] else 'fail'}  "
                f"(runs with a restart: {r['runs_with_restart']}/{n}; {r['seconds']:.0f} s)")
        return cache[k]

    if method == "scan":
        k = k_lo
        while k <= k_hi and not passes(k):
            k += 1
        chosen = value(k) if k <= k_hi else None
    elif method == "bisect":
        # invariant: every grid value <= a fails, every value >= b passes
        # (a and b are evaluated lazily: the end points are tested only if needed)
        a, b = k_lo - 1, k_hi + 1
        while b - a > 1:
            mid = (a + b) // 2
            if passes(mid):
                b = mid
            else:
                a = mid
        chosen = value(b) if b <= k_hi else None
    else:
        raise ValueError(method)
    if chosen is not None and chosen == value(k_lo):
        log(f"[tune] warning: the lower end c0 = {chosen:g} passes; the smallest passing "
            f"c0 may be lower (decrease --c0-range)")
    return chosen, rows


def proven_reference(T: int, n: int, seed: int, workers: int) -> dict:
    """Full tuning runs with the constant of the MDBE analysis, as a reference."""
    tasks = [{"algo": "MDBE", "T": T, "trial": i, "seed": seed, "purpose": "tuning",
              "c0": C0_PROVEN} for i in range(n)]
    rows = run_parallel(tasks, workers, log=None)
    return {"c0": round(C0_PROVEN, 4), "runs": n,
            "runs_with_restart": sum(r["restarts"] > 0 for r in rows),
            "evictions": sum(r["evictions"] for r in rows),
            "regret_over_uniform": round(sum(r["final_regret"] / r["uniform_expected_regret"]
                                             for r in rows) / n, 6)}
