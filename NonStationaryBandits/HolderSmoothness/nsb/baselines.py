"""Baselines: BinningUCB (as in the official code of Nguyen et al.) and uniform play.

BinningUCB follows ``Policy.BinningUCB`` of the official repository of
Nguyen, Gaucher and Vernade: K = int((T / log T)^(1/3)) equal bins, one
initial pull of each bin in index order, then the bin maximizing
``mean + c sqrt(log T / (n + 1e-9))`` (first index on ties, as ``np.argmax``),
and the midpoint of that bin is played.  It never resets its statistics.
c = 1 is the official default.

Uniform play draws x_t ~ U[0, 1] and ignores feedback.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .environment import mean_reward, peak, uniform_gap
from .rng import make_state, next_double


def binning_ucb_bins(T: int) -> np.ndarray:
    K = int(np.power(T / np.log(T), 1.0 / 3.0))
    return np.linspace(0, 1, K + 1)


@njit(cache=True)
def binning_ucb_kernel(T, c, bins, a_env, centre, amp, cycles, seed_env, ckpts):
    """Cumulative regret and uniform-play expected regret at the checkpoints."""
    K = bins.shape[0] - 1
    logT = math.log(T)
    counts = np.zeros(K)
    values = np.zeros(K)
    st_env = make_state(seed_env)
    nck = ckpts.shape[0]
    out_reg = np.zeros(nck)
    out_unif = np.zeros(nck)
    cum = 0.0
    cu = 0.0
    ck = 0
    for t in range(T):
        if t < K:
            i = t
        else:
            i = 0
            bestv = -np.inf
            for k in range(K):
                v = values[k] + c * math.sqrt(logT / (counts[k] + 1e-9))
                if v > bestv:
                    bestv = v
                    i = k
        x = (bins[i] + bins[i + 1]) / 2
        xs = peak(centre, amp, cycles, t, T)
        mu = mean_reward(a_env, xs, x)
        y = 1.0 if next_double(st_env) < mu else 0.0
        cum += 1.0 - mu
        cu += uniform_gap(a_env, xs)
        counts[i] += 1.0
        values[i] += (y - values[i]) / counts[i]
        while ck < nck and ckpts[ck] == t + 1:
            out_reg[ck] = cum
            out_unif[ck] = cu
            ck += 1
    return out_reg, out_unif


@njit(cache=True)
def uniform_kernel(T, a_env, centre, amp, cycles, seed_env, seed_pol, ckpts):
    """Cumulative regret and uniform-play expected regret at the checkpoints."""
    st_env = make_state(seed_env)
    st_pol = make_state(seed_pol)
    nck = ckpts.shape[0]
    out_reg = np.zeros(nck)
    out_unif = np.zeros(nck)
    cum = 0.0
    cu = 0.0
    ck = 0
    for t in range(T):
        x = next_double(st_pol)
        xs = peak(centre, amp, cycles, t, T)
        mu = mean_reward(a_env, xs, x)
        next_double(st_env)  # keep the reward stream aligned with the other policies
        cum += 1.0 - mu
        cu += uniform_gap(a_env, xs)
        while ck < nck and ckpts[ck] == t + 1:
            out_reg[ck] = cum
            out_unif[ck] = cu
            ck += 1
    return out_reg, out_unif
