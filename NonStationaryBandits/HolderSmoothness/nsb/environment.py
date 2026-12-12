"""The quadratic peak environment of the paper's Example.

    mu_t(x) = 1 - A (x - x*(t/T))^2,    x*(u) = centre + amp * sin(2 pi cycles u),

for rounds t = 1, ..., T, with Bernoulli rewards Y_t ~ Ber(mu_t(X_t)).  The
experiment uses the moving peak (A = 1/2, centre = 1/2, amp = 0.4, one cycle).
Setting amp = 0 gives a stationary peak at x = centre, which is used to tune
MDBE's constant c0; each tuning run draws its own peak location in [0.1, 0.9].

Since x* stays in [0, 1], the best mean is 1 in every round, and the kernels
accumulate the exact gap A (X_t - x*)^2, so the reported regret is the exact
pseudo-regret.  Kernels index rounds from 0, so round t uses u = (t + 1) / T.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .rng import make_state, next_double

# the moving peak of the paper (Section 6)
A, CENTRE, AMP, CYCLES = 0.5, 0.5, 0.4, 1.0
# range of the peak location in tuning runs
X0_LOW, X0_HIGH = 0.1, 0.9


@njit(cache=True)
def peak(centre, amp, cycles, t, T):
    """Peak location x*((t + 1) / T) for the 0-based round index t."""
    return centre + amp * math.sin(2.0 * math.pi * cycles * (t + 1.0) / T)


@njit(cache=True)
def mean_reward(a, xs, x):
    z = x - xs
    return 1.0 - a * z * z


@njit(cache=True)
def uniform_gap(a, xs):
    """Expected gap of an action drawn uniformly from [0, 1]."""
    return a * (xs * xs * xs + (1.0 - xs) * (1.0 - xs) * (1.0 - xs)) / 3.0


def tuning_peak_location(seed_build: int) -> float:
    """Peak location of a stationary tuning run, uniform on [X0_LOW, X0_HIGH]."""
    st = make_state(np.uint64(seed_build))
    return X0_LOW + (X0_HIGH - X0_LOW) * next_double(st)


def environment_parameters(stationary: bool, seed_build: int):
    """(A, centre, amp, cycles) of a run."""
    if stationary:
        return A, tuning_peak_location(seed_build), 0.0, CYCLES
    return A, CENTRE, AMP, CYCLES
