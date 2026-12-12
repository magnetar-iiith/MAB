"""Deterministic random streams shared by every policy.

All randomness is drawn from xoshiro256** generators seeded through
splitmix64.  The generators are plain Numba functions operating on a
``uint64[4]`` state array, so the optimized kernel (``mdbe.py``) and the slow
literal implementation (``mdbe_literal.py``) consume exactly the same stream
in exactly the same order.  That is what makes the exact comparison in
``verify_optimized_mdbe_code.py`` possible.

Four independent streams are used per run:

* ``env``    : one uniform per round, ``Y_t = 1{U_t < mu_t(x_t)}``.  It does
               not depend on the policy, so all policies run with the same
               seed see the same reward noise (paired comparisons).
* ``build``  : environment construction (the peak location of a tuning run).
* ``policy`` : the policy's own sampling (MDBE's path, uniform play).
* ``sched``  : MDBE's replay schedule ``R_{s,d}``.

``run_seeds`` derives the four seeds from the base seed with NumPy's
SeedSequence, which is identical on every platform.
"""
from __future__ import annotations

import numpy as np
from numba import njit

_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_INV53 = 1.0 / 9007199254740992.0  # 2**-53


@njit(cache=True)
def _rotl(x, k):
    return (x << np.uint64(k)) | (x >> np.uint64(64 - k))


@njit(cache=True)
def make_state(seed):
    """xoshiro256** state from a 64-bit seed (splitmix64 expansion)."""
    s = np.empty(4, np.uint64)
    z0 = np.uint64(seed)
    for i in range(4):
        z0 = z0 + _GOLDEN
        z = z0
        z = (z ^ (z >> np.uint64(30))) * _M1
        z = (z ^ (z >> np.uint64(27))) * _M2
        s[i] = z ^ (z >> np.uint64(31))
    return s


@njit(cache=True)
def next_u64(s):
    result = _rotl(s[1] * np.uint64(5), 7) * np.uint64(9)
    t = s[1] << np.uint64(17)
    s[2] ^= s[0]
    s[3] ^= s[1]
    s[1] ^= s[2]
    s[0] ^= s[3]
    s[2] ^= t
    s[3] = _rotl(s[3], 45)
    return result


@njit(cache=True)
def next_double(s):
    """Uniform double in [0, 1) with 53 random bits."""
    return float(next_u64(s) >> np.uint64(11)) * _INV53


EXPERIMENT, TUNING = 0, 1


def run_seeds(base_seed: int, purpose: int, horizon: int, trial: int):
    """Four 64-bit seeds (env, build, policy, sched) for one run.

    The seeds depend on the purpose (experiment or tuning), the horizon and
    the trial index, but not on the algorithm, so all algorithms with the
    same trial index face the same reward noise.
    """
    ss = np.random.SeedSequence([int(base_seed), int(purpose), int(horizon), int(trial)])
    return tuple(int(v) for v in ss.generate_state(4, dtype=np.uint64))
