"""Bounds plotted in Figure 1(b) of the paper.

Lower bound: the explicit minimax lower bound of the extended version
(Appendix C).

Everything here follows the explicit statements of the extended version:

* Lemma C.1 (one block): a block of rounds with deterministic envelope q_t and
  N hidden tents of radius 1/(2N) has Bayes regret at least
      Q * (1 - 1/N - sqrt(kappa_N * S / N)),
  Q = sum_t q_t, S = sum_t q_t^2, kappa_N = N^2 / (N^2 - 1), if q_t <= 1/(2N).
* Proposition C.3 (stationary component): one tent of height 1/(2N) for all
  T rounds, for any integer N >= 2.
* Proposition C.4 (time-varying component): blocks of length h, fresh tents,
  envelope H * phi_k((t - s_b - 1/2) / h) with the polynomial bump
  phi_k(y) = (4y(1-y))^k, k = ceil(beta), and the largest height
      H = min{1/(2N), lambda * h^beta / (L_beta * T^beta)}
  that keeps every gap witness in H_T(beta, lambda), where
      L_beta = 4^k * k!  (the Lipschitz constant of phi_k^(k-1), Lemma C.2).
* Theorem C.5: the minimax regret over H_T(beta, lambda) is at least the
  larger of the two bounds, for every choice of N (and h).

``explicit_lower_bound`` maximises over the free integers N and h.  Any
choice gives a valid lower bound, so a search that misses the exact optimum
still returns a valid (slightly smaller) bound.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

_EXACT_SUM_MAX_H = 1_000_000   # midpoint sums are summed exactly up to this h


def bump_order(beta: float) -> int:
    """k = ceil(beta): phi_k is C^(k-1) and its (k-1)-th derivative is Lipschitz."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    return int(math.ceil(beta - 1e-12))


def holder_constant(beta: float) -> float:
    """L_beta = 4^k k! with k = ceil(beta): sup |phi_k^(k)| on [0,1] (Rodrigues'
    formula and |P_k| <= 1), which bounds the Hoelder seminorm of order
    beta - k + 1 of the glued (k-1)-th derivative (Lemma C.2)."""
    k = bump_order(beta)
    return 4.0 ** k * math.factorial(k)


def bump_integrals(k: int) -> tuple[float, float]:
    """I_1 = int phi_k, I_2 = int phi_k^2 (Beta integrals)."""
    f = math.factorial
    return (4.0 ** k * f(k) ** 2 / f(2 * k + 1), 4.0 ** (2 * k) * f(2 * k) ** 2 / f(4 * k + 1))


def bump_second_derivative_bound(k: int, square: bool = False) -> float:
    """Upper bound on sup|phi''| (or sup|(phi^2)''|) on [0,1]:
    phi = u^j with u = 4y(1-y), |u| <= 1, |u'| <= 4, u'' = -8, so
    |phi''| <= j(j-1)*16 + 8j with j = k (or 2k for phi^2)."""
    j = 2 * k if square else k
    return 16.0 * j * (j - 1) + 8.0 * j


@lru_cache(maxsize=None)
def midpoint_sums(k: int, h: int) -> tuple[float, float]:
    """(s1, s2): a lower bound on (1/h) sum_i phi_k((i-1/2)/h) and an upper bound on
    (1/h) sum_i phi_k((i-1/2)/h)^2.  Exact sums for h <= 10^6; beyond, the
    midpoint-rule error bound sup|f''| / (24 h^2) around the integrals."""
    if h <= _EXACT_SUM_MAX_H:
        y = (np.arange(1, h + 1, dtype=np.float64) - 0.5) / h
        phi = (4.0 * y * (1.0 - y)) ** k
        s1 = float(phi.sum()) / h
        s2 = float((phi * phi).sum()) / h
        return s1 * (1 - 1e-12), s2 * (1 + 1e-12)       # guard against round-off
    i1, i2 = bump_integrals(k)
    return (i1 - bump_second_derivative_bound(k) / (24.0 * h * h),
            i2 + bump_second_derivative_bound(k, square=True) / (24.0 * h * h))


def kappa(N: int) -> float:
    return N * N / (N * N - 1.0)


def block_bound(Q: float, S: float, N: int) -> float:
    """Lemma C.1: Q (1 - 1/N - sqrt(kappa_N S / N)), floored at zero."""
    return max(0.0, Q * (1.0 - 1.0 / N - math.sqrt(kappa(N) * S / N)))


def stationary_bound_N(T: int, N: int) -> float:
    """Proposition C.3 for one N: height 1/(2N) on all T rounds."""
    q = 1.0 / (2 * N)
    return block_bound(q * T, q * q * T, N)


def stationary_bound(T: int) -> tuple[float, int]:
    """max over N >= 2 of the stationary bound; returns (bound, best N)."""
    n0 = max(2, int(T ** (1 / 3)))
    cand = range(2, max(8, 6 * n0) + 1)
    vals = [(stationary_bound_N(T, N), N) for N in cand]
    return max(vals)


def temporal_bound_Nh(T: int, beta: float, lam: float, N: int, h: int) -> float:
    """Proposition C.4 for one (N, h)."""
    if not (N >= 2 and 1 <= h <= T):
        return 0.0
    k = bump_order(beta)
    H = min(1.0 / (2 * N), lam * (h / T) ** beta / holder_constant(beta)) if lam > 0 else 0.0
    if H <= 0:
        return 0.0
    s1, s2 = midpoint_sums(k, h)
    K = T // h
    return K * block_bound(H * h * s1, H * H * h * s2, N)


def temporal_bound(T: int, beta: float, lam: float, grid: int = 240) -> tuple[float, int, int]:
    """max over (N, h) of Proposition C.4; returns (bound, N, h)."""
    if lam <= 0:
        return 0.0, 0, 0
    hs = np.unique(np.concatenate([np.arange(1, 65),
                                   np.round(np.geomspace(1, T, grid)).astype(np.int64)]))
    best = (0.0, 0, 0)
    for h in hs:
        h = int(h)
        if h > T:
            continue
        n_star = max(2, int(round(2 * h ** (1 / 3))))
        Ns = np.unique(np.clip(np.round(n_star * np.geomspace(0.25, 4, 41)).astype(int), 2, None))
        for N in Ns:
            v = temporal_bound_Nh(T, beta, lam, int(N), h)
            if v > best[0]:
                best = (v, int(N), h)
    # local refinement around the best (N, h)
    v0, N0, h0 = best
    if h0:
        for h in sorted({max(1, min(T, int(h0 * f))) for f in np.geomspace(0.8, 1.25, 31)}):
            for N in range(max(2, N0 - 6), N0 + 7):
                v = temporal_bound_Nh(T, beta, lam, N, h)
                if v > best[0]:
                    best = (v, N, h)
    return best


def explicit_lower_bound(T: int, beta: float, lam: float) -> dict:
    """Theorem C.5: max of the stationary and time-varying bounds."""
    st, n_st = stationary_bound(int(T))
    tv, n_tv, h_tv = temporal_bound(int(T), beta, lam)
    return {"T": int(T), "bound": max(st, tv), "stationary": st, "N_stationary": n_st,
            "temporal": tv, "N_temporal": n_tv, "h_temporal": h_tv}


def moving_peak_lambda2(A: float = 0.5, amp: float = 0.4) -> float:
    """Smallest lambda for which the natural witness f_x(u) = A (x - x*(u))^2 of the
    moving peak x*(u) = 1/2 + amp sin(2 pi u) satisfies the beta = 2 condition:
    sup_{x,u} |f_x''(u)| = 8 pi^2 A amp (amp + 1/2)."""
    return 8.0 * math.pi ** 2 * A * amp * (amp + 0.5)


# ----------------------------------------------------------------------------
# Upper bound: main-paper Theorem 5.4 (extended version Theorem B.3), the regret
# bound of MDBE on the Hoelder gap class H_T(beta, lambda), 0 < beta <= 2.
# ----------------------------------------------------------------------------
def ngv_constant_floor() -> float:
    """Explicit part of the constant C = c1_bar of the phase-wise MDBE guarantee
    (Nguyen et al., Theorem 2 and Table 2): c1_bar = 12 (c_A + c_B) + 2 with
    c_A = 18 (c0 + c1 + 10), c_B = c3 c4 + c5 + 1, c0 = 3 + 7(e-1)sqrt(2),
    c1 = 7(e-1)sqrt(2), c3 = 140 + 4 c1, c4 = 192 and an unspecified c5 > 0;
    setting c5 = 0 gives a lower bound on the constant (about 489,496)."""
    c1 = 7.0 * (math.e - 1.0) * math.sqrt(2.0)
    c0 = 3.0 + c1
    cA = 18.0 * (c0 + c1 + 10.0)
    cB = (140.0 + 4.0 * c1) * 192.0 + 0.0 + 1.0
    return 12.0 * (cA + cB) + 2.0


def holder_upper_bound(T, beta: float, lam: float, C: float | None = None):
    """Theorem 5.4 before its final simplification:
        C (log T)^2 T^(2/3) (1 + T / h_min)^(1/3),
        h_min = (2 C_beta)^(-3/(3 beta + 1)) (T^beta log T / lambda)^(3/(3 beta + 1)),
    with C_beta = 1 for beta <= 1 and 2 / beta for 1 < beta <= 2 (Lemma 5.2).
    With C = ngv_constant_floor() it is a lower bound on the proven bound."""
    if not 0 < beta <= 2:
        raise ValueError("Theorem 5.4 covers 0 < beta <= 2")
    C = ngv_constant_floor() if C is None else C
    T = np.asarray(T, dtype=float)
    c_beta = 1.0 if beta <= 1 else 2.0 / beta
    expo = 3.0 / (3.0 * beta + 1.0)
    h_min = (2.0 * c_beta) ** (-expo) * (T ** beta * np.log(T) / lam) ** expo
    return C * np.log(T) ** 2 * T ** (2.0 / 3.0) * (1.0 + T / h_min) ** (1.0 / 3.0)
