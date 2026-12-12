"""Check that the optimized MDBE kernel agrees with a literal implementation.

The literal implementation (nsb/mdbe_literal.py) follows the pseudocode of
Nguyen, Gaucher and Vernade (NeurIPS 2025), Section 3 and Appendix B, without
any shortcut.  Both are run with the same random streams on

* the moving quadratic peak of the experiment, and
* the stationary peaks used to tune c0 (random peak location per run),

and every output is compared: the action of every round, the regret, the
restart rounds and the numbers of evictions, replays and blocks.  On the
stationary peaks, the kernel is also run as in tuning (stopping at the first
restart), and its first restart round must equal the literal one.

Example:

    python verify_optimized_mdbe_code.py --horizon 20000 --seed 42 --trials 2 --c0 0.3 0.7

The literal implementation is slow (minutes per run at T = 20,000), so keep
the horizon moderate; runs are spread over --workers processes.  The exit
status is 0 if and only if every output agrees.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time

import numpy as np

from nsb.environment import environment_parameters
from nsb.mdbe import D_BLOCKS, D_EVICTIONS, D_REPLAYS, D_RESTARTS, mdbe_kernel
from nsb.mdbe_literal import mdbe_literal
from nsb.rng import EXPERIMENT, TUNING, run_seeds
from nsb.runs import default_workers


def compare(job) -> tuple[bool, str]:
    T, seed, trial, c0, env = job
    purpose = TUNING if env == "stationary" else EXPERIMENT
    s_env, s_build, s_pol, s_sch = run_seeds(seed, purpose, T, trial)
    params = environment_parameters(env == "stationary", s_build)
    seeds = (np.uint64(s_env), np.uint64(s_pol), np.uint64(s_sch))
    actions = np.empty(T)
    restarts = np.full(T, -1, np.int64)
    t0 = time.perf_counter()
    reg, _, diag, _ = mdbe_kernel(T, c0, *params, *seeds, np.array([T], np.int64),
                                  False, actions, restarts)
    _, _, _, first = mdbe_kernel(T, c0, *params, *seeds, np.array([T], np.int64),
                                 True, np.zeros(0), np.zeros(0, np.int64))
    t1 = time.perf_counter()
    lit = mdbe_literal(T, c0, *params, s_env, s_pol, s_sch)
    t2 = time.perf_counter()
    fast = {"actions": actions, "regret": float(reg[-1]),
            "restarts": [int(r) for r in restarts[:diag[D_RESTARTS]]],
            "evictions": int(diag[D_EVICTIONS]), "replays": int(diag[D_REPLAYS]),
            "blocks": int(diag[D_BLOCKS])}
    checks = {
        "actions": bool(np.array_equal(fast["actions"], lit["actions"])),
        "regret": fast["regret"] == lit["regret"],
        "restart rounds": fast["restarts"] == lit["restarts"],
        "evictions": fast["evictions"] == lit["evictions"],
        "replays": fast["replays"] == lit["replays"],
        "blocks": fast["blocks"] == lit["blocks"],
        "first restart when stopping there": int(first) == (lit["restarts"][0] if lit["restarts"] else -1),
    }
    ok = all(checks.values())
    msg = (f"{env:>10} peak, T={T} seed={seed} trial={trial} c0={c0:g}: {'AGREE' if ok else 'DISAGREE'}  "
           f"(regret {fast['regret']:.4f}, {len(fast['restarts'])} restarts, "
           f"{fast['evictions']} evictions, {fast['replays']} replays, {fast['blocks']} blocks; "
           f"optimized {t1 - t0:.2f} s, literal {t2 - t1:.1f} s)")
    for k, v in checks.items():
        if not v:
            msg += f"\n    mismatch in {k}"
    if not checks["actions"]:
        i = int(np.flatnonzero(fast["actions"] != lit["actions"])[0])
        msg += f"\n    first differing round: {i}"
    return ok, msg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizon", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--trials", type=int, default=1, help="runs per c0 and environment")
    ap.add_argument("--c0", type=float, nargs="+", required=True,
                    help="MDBE constant(s) to test (several values may be given)")
    ap.add_argument("--env", choices=("moving", "stationary", "both"), default="both")
    ap.add_argument("--workers", type=int, default=default_workers())
    args = ap.parse_args()
    envs = ("moving", "stationary") if args.env == "both" else (args.env,)
    jobs = [(args.horizon, args.seed, i, c0, env) for env in envs for c0 in args.c0
            for i in range(args.trials)]
    if args.workers > 1 and len(jobs) > 1:
        with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
            results = pool.map(compare, jobs, chunksize=1)
    else:
        results = [compare(j) for j in jobs]
    for _, msg in results:
        print(msg)
    ok = all(r for r, _ in results)
    print("ALL OUTPUTS AGREE" if ok else "SOME OUTPUTS DISAGREE")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
