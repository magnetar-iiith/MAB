"""Fast and exact implementation of MDBE.

MDBE (Multi-Depth Bin Elimination) is the algorithm of Nguyen, Gaucher and
Vernade, "Non-Stationary Lipschitz Bandits", NeurIPS 2025 (arXiv:2505.18871):
Section 3 (Algorithms 1-2, eviction rule (*)) and the full pseudocode of
Appendix B.  Paper references below are to that paper ("NGV").

What the policy does (NGV Sec. 3 / App. B)
------------------------------------------
* Episodes consist of blocks m = 1, 2, ...  Block m lasts 8^m rounds and its
  master depth is m (2^m dyadic bins of width 2^-m).  An episode ends early,
  and a new one starts at block 1, when the master set B_MASTER(m) is empty.
* At the start of block m, a replay at depth d in {1, ..., m-1} is scheduled
  at every offset s - tau = k 8^d, k = 1, ..., 8^(m-d) - 1, independently with
  probability sqrt(8^d / (s - tau)) = 1/sqrt(k)  (NGV Eq. (1)).  Depth-0
  replays (App. B loops over d = 0, ..., m-1) are omitted: T_0 has a single
  bin, so a depth-0 replay can neither evict anything nor change the sampling
  distribution.  A replay at depth d lasts 8^d rounds or until the block ends,
  and resets B_t(d) to all of T_d when it starts.
* Sampling (NGV Alg. 2): pick a bin uniformly among the active bins of the
  shallowest active depth, then descend through the active depths choosing an
  active child uniformly; if a bin has no active child at the next active depth,
  draw the action uniformly from that bin; otherwise draw it uniformly from
  the deepest bin reached.
* Estimates (NGV Eq. (2)): mu_hat_t(B) = Y_t / P(x_t in B | F_{t-1}) 1{x_t in B}.
* Eviction (NGV (*)): during a replay at depth d started at S_d, an active bin
  B is evicted at the end of round t if for some active B' and some
  S_d <= s1 < s2 = t,
      sum_{r=s1}^{s2} (mu_hat_r(B') - mu_hat_r(B))
          > c0 log(T) sqrt((s2-s1) 2^d  v  4^d) + 4 (s2-s1) / 2^d.
  Evicting B removes B and all its descendants at every active depth >= d,
  including the master depth (App. B).  The master depth is never reset
  inside a block, so B_t(m) = B_MASTER(m) throughout the block.
  All bins active at round t are valid challengers at round t, and all
  evictions of round t take effect at the end of round t (NGV Remark 2 and
  the definition of B_[s1,s2](d)).

Why the fast path is exact
--------------------------
1. Rewards are in [0, 1], so every estimate is >= 0 and every window sum of
   mu_hat(B') - mu_hat(B) can only *increase* in a round where B' is the bin
   hit at that depth.  The threshold is nondecreasing in the window length.
   Hence a pair (B', B) that did not violate (*) at the end of round t-1 can
   only violate it at round t if B' was hit at round t (with Y_t > 0), or if
   B' was hit at round t-1 and the new window [t-1, t] violates; the latter
   is impossible when c0 log(T) >= 1 because a single estimate is at most 2^d
   (P(x_t in B) >= 2^-d, NGV Sec. 5.1) and is checked explicitly otherwise.
   So each round only the (at most two) challengers per depth are tested
   against every other active bin.
2. For one challenger/defender pair, the maximum over start times is found
   with per-bin prefix sums stored every C rounds.  Over a range of start
   offsets [lo, hi] the window sum is at most
       D(n) - P_h(lo-1) + P_B(hi-1),
   because prefix sums are nondecreasing, and the threshold is at least
   f(n - hi).  Ranges whose bound is <= 0 are discarded without changing the
   outcome; the remaining chunks are scanned exactly.  Inside a run of rounds
   in which neither bin is hit the window sum is constant and the threshold
   decreases with the start time, so only start offsets at hits (and the last
   offset of each scanned stretch) need to be evaluated.

Because neither shortcut can change a decision, the policy's actions are
identical, round for round, to those of the literal implementation in
``mdbe_literal.py`` when both consume the same random streams (checked by
``verify_optimized_mdbe_code.py``).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .environment import mean_reward, peak, uniform_gap
from .rng import make_state, next_double

# diagnostic slots
D_BLOCKS, D_RESTARTS, D_EVICTIONS, D_REPLAYS, D_CHECKS, D_SCANS, D_RANGES, D_MAXM = range(8)
N_DIAG = 8
USE_BOUNDS = True   # prefix-sum range bounds (shortcut 2)


@njit(cache=True)
def depth_cap(T):
    """Largest master depth reachable within T rounds (single episode)."""
    m = 0
    cum = 0
    p = 1
    while cum < T:
        m += 1
        p *= 8
        cum += p
    return m


@njit(cache=True)
def _thr(L, a, K, K2, b):
    v = L * K
    if v < K2:
        v = K2
    return a * math.sqrt(v) + b * L


@njit(cache=True)
def _count_active(actbin, d, lo, hi):
    c = 0
    for j in range(lo, hi):
        if actbin[d, j]:
            c += 1
    return c


@njit(cache=True)
def _rth_active(actbin, d, lo, hi, r):
    c = 0
    for j in range(lo, hi):
        if actbin[d, j]:
            if c == r:
                return j
            c += 1
    return -1


@njit(cache=True)
def _challenger_prep(h, n, Ph, Q, qrow_h, C, a, K, K2, b, use_bounds):
    """Defender-independent bounds for challenger h at offset n.

    Dropping the defender's mass (>= 0) gives, for start offsets o in chunks
    [c1, c2], window sum <= Ph(n) - Q[h, c1] and threshold >= f(n - end(c2)).
    Returns (scan_partial, c_start): whether the current partial chunk can
    contain a violation for *some* defender, and the newest complete chunk
    that still has to be examined defender by defender (chunks above it are
    safe for every defender).
    """
    c_cur = n // C
    if not use_bounds:
        return True, c_cur - 1
    # partial chunk: window sum <= Ph(n) - Q[h, c_cur], threshold >= f(1)
    scan_partial = Ph - Q[qrow_h + c_cur] > _thr(1.0, a, K, K2, b)
    c2 = c_cur - 1
    while c2 >= 0:
        L = float(n - ((c2 + 1) * C - 1))
        target = Ph - _thr(L, a, K, K2, b)
        if Q[qrow_h + c2] < target:
            break
        if Q[qrow_h] >= target:
            return scan_partial, -1
        hi_ = c2
        step = 1
        lo_ = 0
        while True:
            probe = c2 - step
            if probe <= 0:
                lo_ = 0
                break
            if Q[qrow_h + probe] >= target:
                hi_ = probe
                step <<= 1
            else:
                lo_ = probe
                break
        while hi_ - lo_ > 1:
            mid = (lo_ + hi_) >> 1
            if Q[qrow_h + mid] >= target:
                hi_ = mid
            else:
                lo_ = mid
        c2 = hi_ - 1
    return scan_partial, c2


@njit(cache=True)
def _violates(h, B, n, Ph, PB, Q, qrow_h, qrow_B, hb, hv, li0, C,
              a, K, K2, b, use_bounds, diag, scan_partial, c_start):
    """True iff some window [s1, n] (offsets, s1 <= n-1) violates (*) for
    challenger h against defender B.  Exact (see module docstring)."""
    Dn = Ph - PB
    c_cur = n // C
    # --- current (partial) chunk: start offsets c_cur*C .. n-1, scanned exactly
    if scan_partial:
        ph = Q[qrow_h + c_cur]
        pb = Q[qrow_B + c_cur]
        o = c_cur * C
        while o < n:
            e = hb[li0 + o]
            if e == h or e == B or o == n - 1:
                if Dn - (ph - pb) > _thr(float(n - o), a, K, K2, b):
                    return True
                if e == h:
                    ph += hv[li0 + o]
                elif e == B:
                    pb += hv[li0 + o]
            o += 1
    # --- complete chunks 0 .. c_start, newest first (newer ones are safe)
    c2 = c_start
    while c2 >= 0:
        L = float(n - ((c2 + 1) * C - 1))
        target = Dn + Q[qrow_B + c2 + 1] - _thr(L, a, K, K2, b)
        if use_bounds and Q[qrow_h + c2] >= target:
            diag[D_RANGES] += 1
            if Q[qrow_h] >= target:  # Q[h, 0] == 0: every older chunk is safe too
                return False
            hi_ = c2
            step = 1
            lo_ = 0
            while True:
                probe = c2 - step
                if probe <= 0:
                    lo_ = 0
                    break
                if Q[qrow_h + probe] >= target:
                    hi_ = probe
                    step <<= 1
                else:
                    lo_ = probe
                    break
            while hi_ - lo_ > 1:
                mid = (lo_ + hi_) >> 1
                if Q[qrow_h + mid] >= target:
                    hi_ = mid
                else:
                    lo_ = mid
            c2 = hi_ - 1
        else:
            diag[D_SCANS] += 1
            ph = Q[qrow_h + c2]
            pb = Q[qrow_B + c2]
            o0 = c2 * C
            o1 = o0 + C
            for o in range(o0, o1):
                e = hb[li0 + o]
                if e == h or e == B or o == o1 - 1:
                    if Dn - (ph - pb) > _thr(float(n - o), a, K, K2, b):
                        return True
                    if e == h:
                        ph += hv[li0 + o]
                    elif e == B:
                        pb += hv[li0 + o]
            c2 -= 1
    return False


@njit(cache=True)
def mdbe_kernel(T, c0, a_env, centre, amp, cycles, seed_env, seed_pol, seed_sch,
                ckpts, stop_at_restart, actions_out, restarts_out):
    """Run MDBE for T rounds on the quadratic peak (environment.py).

    Returns the cumulative regret and the cumulative expected regret of
    uniform play at the checkpoints, a diagnostics vector (blocks, restarts,
    evictions, replays, ...) and the round of the first restart (-1 if none).
    With ``stop_at_restart`` the run ends at its first restart (used for
    tuning).  If ``actions_out`` has length T, the actions are written into it;
    the first ``len(restarts_out)`` restart rounds are written into ``restarts_out``.
    """
    use_bounds = USE_BOUNDS
    a = c0 * math.log(T)
    Dc = depth_cap(T)
    KMAX = 1 << Dc
    Kd = np.empty(Dc + 1, np.int64)
    Wd = np.empty(Dc + 1, np.int64)
    Cd = np.empty(Dc + 1, np.int64)
    nq = np.empty(Dc + 1, np.int64)
    lb = np.empty(Dc + 1, np.int64)
    qb = np.empty(Dc + 1, np.int64)
    Kf = np.empty(Dc + 1, np.float64)
    K2f = np.empty(Dc + 1, np.float64)
    bf = np.empty(Dc + 1, np.float64)
    need_prev = np.zeros(Dc + 1, np.bool_)
    tot_log = 0
    tot_q = 0
    for d in range(Dc + 1):
        Kd[d] = 1 << d
        w = 1
        for _ in range(d):
            w *= 8
            if w >= T:
                break
        if w > T:
            w = T
        Wd[d] = w
        c = 32
        while Kd[d] * (w // c + 2) > 8000000 and c < w:
            c *= 2
        Cd[d] = c
        nq[d] = w // c + 2
        lb[d] = tot_log
        tot_log += w
        qb[d] = tot_q
        tot_q += Kd[d] * nq[d]
        Kf[d] = float(Kd[d])
        K2f[d] = float(Kd[d]) * float(Kd[d])
        bf[d] = 4.0 / float(Kd[d])
        # can a single estimate (<= 2^d) exceed the 1-round threshold?
        need_prev[d] = _thr(1.0, a, Kf[d], K2f[d], bf[d]) < Kf[d]
    hb = np.empty(tot_log, np.int32)
    hv = np.empty(tot_log, np.float64)
    Q = np.zeros(tot_q, np.float64)
    actbin = np.zeros((Dc + 1, KMAX), np.bool_)
    marked = np.zeros((Dc + 1, KMAX), np.bool_)
    nact = np.zeros(Dc + 1, np.int64)
    P = np.zeros((Dc + 1, KMAX), np.float64)
    dact = np.zeros(Dc + 1, np.bool_)
    S = np.zeros(Dc + 1, np.int64)
    E = np.zeros(Dc + 1, np.int64)
    preached = np.zeros(Dc + 1, np.bool_)
    pj = np.zeros(Dc + 1, np.int64)
    pp = np.zeros(Dc + 1, np.float64)
    prev_h = np.full(Dc + 1, -1, np.int64)
    prev_t = np.full(Dc + 1, -1, np.int64)
    mark_d = np.empty((Dc + 1) * KMAX, np.int64)
    mark_b = np.empty((Dc + 1) * KMAX, np.int64)

    st_env = make_state(seed_env)
    st_pol = make_state(seed_pol)
    st_sch = make_state(seed_sch)

    nck = ckpts.shape[0]
    out_reg = np.zeros(nck)
    out_unif = np.zeros(nck)
    diag = np.zeros(N_DIAG, np.int64)
    first_restart = -1
    record_actions = actions_out.shape[0] == T

    t = 0
    ck = 0
    cum = 0.0
    cum_unif = 0.0
    while t < T:  # ---------------- episodes
        m = 1
        while t < T:  # ------------ blocks
            tau = t
            blen = 1
            for _ in range(m):
                blen *= 8
            bend = tau + blen
            if bend > T:
                bend = T
            diag[D_BLOCKS] += 1
            if m > diag[D_MAXM]:
                diag[D_MAXM] = m
            # replay schedule R_{s,d} for this block (NGV Eq. (1))
            nmax = 0
            for d in range(1, m):
                pw = 1
                for _ in range(m - d):
                    pw *= 8
                nmax += pw - 1
            ev_off = np.empty(nmax, np.int64)
            ev_d = np.empty(nmax, np.int64)
            nev = 0
            for d in range(1, m):
                step = 1
                for _ in range(d):
                    step *= 8
                kmax = 1
                for _ in range(m - d):
                    kmax *= 8
                kmax -= 1
                for k in range(1, kmax + 1):
                    u = next_double(st_sch)
                    if u < 1.0 / math.sqrt(k):
                        ev_off[nev] = k * step
                        ev_d[nev] = d
                        nev += 1
            keys = ev_off[:nev] * 64 + ev_d[:nev]
            order = np.argsort(keys)
            so = ev_off[:nev][order]
            sd = ev_d[:nev][order]
            # master replay
            for d in range(Dc + 1):
                dact[d] = False
            dact[m] = True
            S[m] = tau
            E[m] = tau + blen
            for j in range(Kd[m]):
                actbin[m, j] = True
                P[m, j] = 0.0
                Q[qb[m] + j * nq[m]] = 0.0
            nact[m] = Kd[m]
            prev_h[m] = -1
            prev_t[m] = -1
            ep = 0
            shift = False
            while t < bend:
                ob = t - tau
                # replays that end at round t, then replays that start at t
                for d in range(1, m):
                    if dact[d] and E[d] == t:
                        dact[d] = False
                while ep < nev and so[ep] == ob:
                    d = sd[ep]
                    dact[d] = True
                    S[d] = t
                    E[d] = t + Kd[d] * Kd[d] * Kd[d]
                    for j in range(Kd[d]):
                        actbin[d, j] = True
                        P[d, j] = 0.0
                        Q[qb[d] + j * nq[d]] = 0.0
                    nact[d] = Kd[d]
                    prev_h[d] = -1
                    prev_t[d] = -1
                    diag[D_REPLAYS] += 1
                    ep += 1
                # ---- hierarchical sampling (NGV Alg. 2)
                for d in range(m + 1):
                    preached[d] = False
                d0 = m
                for d in range(1, m + 1):
                    if dact[d]:
                        d0 = d
                        break
                cnt = nact[d0]
                r = int(next_double(st_pol) * cnt)
                if r >= cnt:
                    r = cnt - 1
                cj = _rth_active(actbin, d0, 0, Kd[d0], r)
                p = 1.0 / cnt
                preached[d0] = True
                pj[d0] = cj
                pp[d0] = p
                cd = d0
                for d in range(d0 + 1, m + 1):
                    if not dact[d]:
                        continue
                    sh = d - cd
                    lo = cj << sh
                    hi = (cj + 1) << sh
                    cnt = _count_active(actbin, d, lo, hi)
                    if cnt == 0:
                        break
                    r = int(next_double(st_pol) * cnt)
                    if r >= cnt:
                        r = cnt - 1
                    cj = _rth_active(actbin, d, lo, hi, r)
                    p = p / cnt
                    preached[d] = True
                    pj[d] = cj
                    pp[d] = p
                    cd = d
                x = (cj + next_double(st_pol)) / Kf[cd]
                if record_actions:
                    actions_out[t] = x
                # ---- environment (best mean is 1 in every round)
                xs = peak(centre, amp, cycles, t, T)
                mu = mean_reward(a_env, xs, x)
                y = 1.0 if next_double(st_env) < mu else 0.0
                cum += 1.0 - mu
                cum_unif += uniform_gap(a_env, xs)
                # ---- importance-weighted estimates (NGV Eq. (2))
                for d in range(1, m + 1):
                    if not dact[d]:
                        continue
                    o = t - S[d]
                    li = lb[d] + o
                    if preached[d] and y > 0.0:
                        v = y / pp[d]
                        hb[li] = pj[d]
                        hv[li] = v
                        P[d, pj[d]] += v
                    else:
                        hb[li] = -1
                        hv[li] = 0.0
                    if (o + 1) % Cd[d] == 0:
                        cc = (o + 1) // Cd[d]
                        base = qb[d] + cc
                        for j in range(Kd[d]):
                            Q[base + j * nq[d]] = P[d, j]
                # ---- eviction tests (NGV (*)), all against B_t(d)
                nmark = 0
                for d in range(1, m + 1):
                    if not dact[d]:
                        continue
                    n = t - S[d]
                    h1 = pj[d] if (preached[d] and y > 0.0) else -1
                    if n >= 1:
                        h0 = -1
                        if need_prev[d] and prev_t[d] == t - 1 and prev_h[d] != h1:
                            if actbin[d, prev_h[d]]:
                                h0 = prev_h[d]
                        for ci in range(2):   # the (at most two) challengers of shortcut 1
                            h = h1 if ci == 0 else h0
                            if h < 0:
                                continue
                            qrow_h = qb[d] + h * nq[d]
                            scan_p, c_start = _challenger_prep(h, n, P[d, h], Q, qrow_h, Cd[d], a,
                                                               Kf[d], K2f[d], bf[d], use_bounds)
                            if (not scan_p) and c_start < 0:
                                continue  # no defender can be evicted by h this round
                            for B in range(Kd[d]):
                                if B == h or (not actbin[d, B]) or marked[d, B]:
                                    continue
                                diag[D_CHECKS] += 1
                                if _violates(h, B, n, P[d, h], P[d, B], Q, qrow_h,
                                             qb[d] + B * nq[d], hb, hv, lb[d], Cd[d],
                                             a, Kf[d], K2f[d], bf[d], use_bounds, diag,
                                             scan_p, c_start):
                                    marked[d, B] = True
                                    mark_d[nmark] = d
                                    mark_b[nmark] = B
                                    nmark += 1
                    if h1 >= 0:
                        prev_h[d] = h1
                        prev_t[d] = t
                    else:
                        prev_t[d] = -1
                # ---- apply this round's evictions (B and descendants at active depths >= d)
                for k in range(nmark):
                    d = mark_d[k]
                    B = mark_b[k]
                    marked[d, B] = False
                    if not actbin[d, B]:
                        continue
                    diag[D_EVICTIONS] += 1
                    for dd in range(d, m + 1):
                        if not dact[dd]:
                            continue
                        sh = dd - d
                        for j in range(B << sh, (B + 1) << sh):
                            if actbin[dd, j]:
                                actbin[dd, j] = False
                                nact[dd] -= 1
                t += 1
                while ck < nck and ckpts[ck] == t:
                    out_reg[ck] = cum
                    out_unif[ck] = cum_unif
                    ck += 1
                if nact[m] == 0:
                    shift = True
                    break
            if shift:
                if diag[D_RESTARTS] == 0:
                    first_restart = t
                if diag[D_RESTARTS] < restarts_out.shape[0]:
                    restarts_out[diag[D_RESTARTS]] = t
                diag[D_RESTARTS] += 1
                if stop_at_restart:
                    return out_reg, out_unif, diag, first_restart
                break
            m += 1
    return out_reg, out_unif, diag, first_restart
