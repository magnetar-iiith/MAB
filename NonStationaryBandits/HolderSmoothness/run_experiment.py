"""Tune MDBE's constant c0, then run MDBE, BinningUCB and uniform play on the
moving quadratic peak, and write the results and Figure 1 of the paper.

Example (the run reported in the paper):

    python run_experiment.py --horizon 10000000 --seed 42 --trials 10 --tune 0.1

Steps:

1. With ``--tune X``: tune c0 on stationary quadratic peaks at the horizon T
   (see nsb/tuning.py).  The selected c0 is the smallest value on the grid
   ``--precision * k`` inside ``--c0-range`` for which fewer than X *
   ``--tune-trials`` runs restart.  A run stops at its first restart, and the
   runs of one c0 stop as soon as too many have restarted.  ``--search``
   chooses an increasing scan (default) or bisection.  The constant of the
   MDBE analysis, c0 = 3 + 7(e-1)sqrt(2), is also run in full as a reference.
   Without ``--tune``, give ``--c0``.
2. Run the three algorithms on the moving peak for every horizon of the grid
   10^4, 3*10^4, 10^5, ... up to ``--horizon`` (the horizon itself included),
   with ``--trials`` runs each.  Runs with the same trial index share their
   random seeds, so all algorithms see the same reward noise.
3. Write the results and Figure 1 into ``--out``.

Runs are distributed over ``--workers`` processes; apart from timings, the
results do not depend on the number of workers.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t, wilcoxon

from nsb.bounds import explicit_lower_bound, holder_upper_bound, moving_peak_lambda2, ngv_constant_floor
from nsb.environment import A, AMP, CENTRE, CYCLES, X0_HIGH, X0_LOW
from nsb.figures import make_figure
from nsb.runs import ALGORITHMS, C0_PROVEN, UCB_C, default_workers, run_parallel
from nsb.tuning import max_restarts, proven_reference, search_c0

BOUND_BETA = 2.0   # Hoelder order of the class H_T(2, lambda_2) used for both bounds


def horizon_grid(T: int, T_min: int) -> list[int]:
    """1 and 3 times powers of ten from T_min up to T, with T itself."""
    grid, base = [], 1
    while base * 3 < T_min:
        base *= 10
    while True:
        for m in (1, 3):
            v = m * base
            if T_min <= v < T:
                grid.append(v)
        if base * 10 >= T:
            break
        base *= 10
    return sorted(set(grid + [T]))


def wilcoxon_p(x: list[float], y: list[float]) -> float:
    """Two-sided Wilcoxon signed-rank p-value for paired samples."""
    if all(a == b for a, b in zip(x, y)):
        return 1.0
    return float(wilcoxon(x, y, alternative="two-sided").pvalue)


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)


def tune(args, log) -> tuple[float, list[dict]]:
    n = args.tune_trials or args.trials
    lo, hi = args.c0_range
    chosen, rows = search_c0(args.horizon, n, args.seed, args.tune, lo, hi, args.precision,
                             args.search, args.workers, log)
    for r in rows:
        r["selected"] = r["c0"] == chosen
    if chosen is None:
        log(f"[tune] warning: no c0 up to {hi:g} passes; using the constant of the analysis")
        chosen = C0_PROVEN
    ref = proven_reference(args.horizon, n, args.seed, args.workers)
    ref.update(passed=ref["runs_with_restart"] <= max_restarts(args.tune, n),
               selected=chosen == C0_PROVEN, step="reference")
    rows.append(ref)
    log(f"[tune] reference c0 = {C0_PROVEN:.2f} (analysis): restarts in {ref['runs_with_restart']}/{n} "
        f"runs, {ref['evictions']} evictions, regret / uniform-play regret = "
        f"{ref['regret_over_uniform']:.4f}")
    log(f"[tune] selected c0 = {chosen:g}")
    cols = ("step", "c0", "runs", "runs_with_restart", "passed", "selected", "evictions",
            "regret_over_uniform", "seconds")
    return chosen, [{k: r.get(k, "") for k in cols} for r in rows]


def summarize(rows: list[dict], horizons: list[int]) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[(r["algo"], r["T"])].append(r)
    out = []
    for T in horizons:
        reg = {a: {r["trial"]: r["final_regret"] for r in by[(a, T)]} for a in ALGORITHMS}
        trials = sorted(reg["MDBE"])
        for algo in ALGORITHMS:
            rs = by[(algo, T)]
            x = np.array([r["final_regret"] for r in rs])
            ratio = np.array([r["final_regret"] / r["uniform_expected_regret"] for r in rs])
            n = len(x)
            sd = float(x.std(ddof=1)) if n > 1 else 0.0
            half = float(student_t.ppf(0.975, n - 1)) * sd / math.sqrt(n) if n > 1 else 0.0
            row = {"algo": algo, "T": T, "runs": n, "mean_regret": round(float(x.mean()), 2),
                   "sd": round(sd, 2), "ci95_halfwidth": round(half, 2),
                   "regret_over_uniform": round(float(ratio.mean()), 4),
                   "mean_restarts": round(float(np.mean([r["restarts"] for r in rs])), 2),
                   "mean_evictions": round(float(np.mean([r["evictions"] for r in rs])), 1),
                   "mean_seconds": round(float(np.mean([r["seconds"] for r in rs])), 2)}
            if algo == "MDBE":
                row["beats_uniform"] = sum(reg["MDBE"][k] < reg["Uniform"][k] for k in trials)
                row["wilcoxon_p_vs_uniform"] = round(wilcoxon_p([reg["MDBE"][k] for k in trials],
                                                                [reg["Uniform"][k] for k in trials]), 6)
            if algo == "BinningUCB":
                row["beats_mdbe"] = sum(reg["BinningUCB"][k] < reg["MDBE"][k] for k in trials)
                row["wilcoxon_p_vs_mdbe"] = round(wilcoxon_p([reg["BinningUCB"][k] for k in trials],
                                                             [reg["MDBE"][k] for k in trials]), 6)
            out.append(row)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizon", type=int, required=True, help="largest horizon T")
    ap.add_argument("--seed", type=int, required=True, help="base random seed")
    ap.add_argument("--trials", type=int, required=True, help="runs per algorithm and horizon")
    ap.add_argument("--tune", type=float, default=None, metavar="X",
                    help="tune c0: smallest c0 whose false-restart frequency is below X")
    ap.add_argument("--c0", type=float, default=None, help="MDBE constant (instead of --tune)")
    ap.add_argument("--tune-trials", type=int, default=None, metavar="N",
                    help="tuning runs per c0 (default: --trials)")
    ap.add_argument("--c0-range", type=float, nargs=2, default=(0.1, 2.0), metavar=("LO", "HI"),
                    help="range searched for c0 (default: 0.1 2.0)")
    ap.add_argument("--precision", type=float, default=0.05,
                    help="grid step of the c0 search (default: 0.05)")
    ap.add_argument("--search", choices=("scan", "bisect"), default="scan",
                    help="increasing scan (default) or bisection; see nsb/tuning.py")
    ap.add_argument("--min-horizon", type=int, default=10_000)
    ap.add_argument("--workers", type=int, default=default_workers())
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    if (args.tune is None) == (args.c0 is None):
        ap.error("give exactly one of --tune X and --c0 C")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    t_start = time.time()
    log(f"python {sys.version.split()[0]} on {platform.platform()}, {args.workers} worker processes")
    log(f"command: {' '.join(sys.argv)}")
    c0 = args.c0
    if args.tune is not None:
        c0, tuning_rows = tune(args, log)
        write_csv(out / "tuning.csv", tuning_rows)
    t_tuned = time.time()

    horizons = horizon_grid(args.horizon, args.min_horizon)
    Tmax = max(horizons)
    log(f"[run] moving peak, horizons {horizons}, {args.trials} runs, MDBE c0 = {c0:g}, "
        f"BinningUCB c = {UCB_C:g}")
    tasks = [{"algo": algo, "T": T, "trial": i, "seed": args.seed, "purpose": "experiment",
              "c0": c0 if algo == "MDBE" else "", "record": T == Tmax}
             for T in horizons for algo in ALGORITHMS for i in range(args.trials)]
    rows = run_parallel(tasks, args.workers, log=log)

    traj_rows, traj = [], {}
    for algo in ALGORITHMS:
        curves = [r.pop("trajectory") for r in rows if r["algo"] == algo and r["T"] == Tmax]
        t = np.array(curves[0][0])
        Y = np.array([c[1] for c in curves])
        sd = Y.std(0, ddof=1) if len(Y) > 1 else np.zeros(len(t))
        traj[algo] = (t, Y.mean(0), sd)
        for k, tt in enumerate(t):
            traj_rows.append({"algo": algo, "round": int(tt),
                              "mean_cumulative_regret": round(float(Y[:, k].mean()), 2),
                              "sd": round(float(sd[k]), 2)})
    write_csv(out / "runs.csv", rows)
    write_csv(out / "trajectories.csv", traj_rows)
    summary = summarize(rows, horizons)
    write_csv(out / "summary.csv", summary)

    lam2 = moving_peak_lambda2(A, AMP)
    T_curve = np.unique(np.round(np.geomspace(min(horizons), Tmax, 41)).astype(np.int64))
    lower = np.array([explicit_lower_bound(int(T), BOUND_BETA, lam2)["bound"] for T in T_curve])
    upper = holder_upper_bound(T_curve, BOUND_BETA, lam2)
    write_csv(out / "bounds.csv", [{"T": int(T), "minimax_lower_bound": round(float(lo), 2),
                                    "proven_upper_bound": float(f"{up:.6g}")}
                                   for T, lo, up in zip(T_curve, lower, upper)])
    mdbe = {r["T"]: r for r in summary if r["algo"] == "MDBE"}
    make_figure(str(out / "quadratic_peak_results"), c0, traj, horizons,
                np.array([mdbe[T]["mean_regret"] for T in horizons]),
                np.array([mdbe[T]["ci95_halfwidth"] for T in horizons]),
                {"T": T_curve, "lower": lower, "upper": upper})

    import numba
    import scipy
    config = {"horizon": args.horizon, "horizons": horizons, "seed": args.seed, "trials": args.trials,
              "tune": args.tune, "tune_trials": (args.tune_trials or args.trials) if args.tune else None,
              "c0_range": list(args.c0_range) if args.tune else None,
              "precision": args.precision if args.tune else None,
              "search": args.search if args.tune else None, "c0": c0,
              "binning_ucb_c": UCB_C,
              "environment": {"A": A, "centre": CENTRE, "amp": AMP, "cycles": CYCLES,
                              "tuning_peak_range": [X0_LOW, X0_HIGH]},
              "bounds": {"beta": BOUND_BETA, "lambda_2": lam2, "ngv_constant_floor": ngv_constant_floor()},
              "python": sys.version.split()[0], "numpy": np.__version__, "numba": numba.__version__,
              "scipy": scipy.__version__, "platform": platform.platform(), "workers": args.workers,
              "tuning_seconds": round(t_tuned - t_start, 1),
              "wall_clock_seconds": round(time.time() - t_start, 1)}
    (out / "config.json").write_text(json.dumps(config, indent=2))

    log("\nfinal regret (mean over runs) and ratio to uniform play's expected regret")
    log(f"{'T':>10} " + " ".join(f"{a:>22}" for a in ALGORITHMS))
    for T in horizons:
        cells = [next(f"{r['mean_regret']:>12.1f} ({r['regret_over_uniform']:.3f})"
                      for r in summary if r["algo"] == a and r["T"] == T) for a in ALGORITHMS]
        log(f"{T:>10} " + " ".join(f"{c:>22}" for c in cells))
    log(f"\nbounds at T = {Tmax}: minimax lower bound {lower[-1]:.4g}, proven upper bound {upper[-1]:.4g}")
    log(f"results in {out.resolve()} ({time.time() - t_start:.0f} s)")
    logf.close()


if __name__ == "__main__":
    main()
