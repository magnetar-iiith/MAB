"""Literal implementation of MDBE (slow; used only for verification).

This follows the pseudocode of Nguyen, Gaucher and Vernade, "Non-Stationary
Lipschitz Bandits" (NeurIPS 2025), Section 3 (Algorithms 1-2, Eqs. (1)-(2),
rule (*)) and Appendix B, as restated in Appendix A of our extended version, with
no shortcut:

* episodes of blocks m = 1, 2, ...; block m lasts 8^m rounds and has master
  depth m (2^m dyadic bins); a new episode (restart) starts at block 1 as soon
  as the master set is empty;
* at the start of block m, a replay at depth d is drawn for every offset
  s - tau = k 8^d (k = 1, ..., 8^(m-d) - 1) with probability
  sqrt(8^d / (s - tau)) (Eq. (1)); a replay lasts 8^d rounds (or until the
  block ends) and resets its own depth to all 2^d bins;
* sampling (Algorithm 2): a uniform active bin at the shallowest active depth,
  then a uniform active child at each deeper active depth, stopping when the
  current bin has no active child; the action is uniform in the last bin;
* estimates (Eq. (2)): mu_hat_t(B) = Y_t 1{X_t in B} / P(X_t in B | F_{t-1})
  for every active bin B at every active depth, where P(X_t in B | F_{t-1})
  is computed from the full distribution of Algorithm 2 (all paths), not from
  the path that was drawn;
* eviction (rule (*)): at every active depth d, an active bin B is evicted,
  together with its descendants at the active depths >= d, if for some window
  [s1, s2] inside the current replay and some bin B' that stayed active
  throughout [s1, s2],
      sum_{s=s1}^{s2} (mu_hat_s(B') - mu_hat_s(B))
          > c0 log(T) sqrt(max((s2 - s1) 2^d, 4^d)) + 4 (s2 - s1) / 2^d.
  The set of bins active throughout [s1, s2] is the intersection of the
  recorded active sets of those rounds.

Conventions fixed in Appendix A of the extended version: depth-0 replays are not
drawn (the single bin of depth 0 can neither be evicted nor change the
sampling distribution); windows have s1 < s2; all evictions of a round are
decided from the active sets of that round and applied at its end (NGV
Remark 2).  Each round, only windows ending at the current round are tested:
a window ending earlier was tested in its last round against active sets that
contained the current ones.

The implementation consumes the random streams in the same order as the
optimized kernel ``mdbe.py``, so both must produce identical outputs.
"""
from __future__ import annotations

import math

import numpy as np

from .environment import mean_reward, peak
from .rng import make_state, next_double


def bin_probabilities(depths, active):
    """P(X_t in B) for every bin B of every active depth, under Algorithm 2.

    ``depths``: sorted active depths; ``active[d]``: set of active bins.
    Returns {d: array of length 2^d}.
    """
    d0 = depths[0]
    cur = {(d0, b): 1.0 / len(active[d0]) for b in active[d0]}
    terminal = []                                # (depth, bin, probability)
    for d in depths[1:]:
        nxt = {}
        for (cd, b), p in cur.items():
            children = [c for c in active[d] if (c >> (d - cd)) == b]
            if not children:
                terminal.append((cd, b, p))      # the action is uniform in b
            else:
                for c in children:
                    nxt[(d, c)] = nxt.get((d, c), 0.0) + p / len(children)
        cur = nxt
    terminal += [(cd, b, p) for (cd, b), p in cur.items()]
    probs = {}
    for d in depths:
        v = np.zeros(2 ** d)
        for e, b, p in terminal:
            if e <= d:                            # b splits into 2^(d-e) bins of depth d
                v[b << (d - e):(b + 1) << (d - e)] += p / 2 ** (d - e)
            else:                                 # b lies inside one bin of depth d
                v[b >> (e - d)] += p
        probs[d] = v
    return probs


def mdbe_literal(T, c0, a_env, centre, amp, cycles, seed_env, seed_pol, seed_sch):
    """Returns a dict with the actions, regret, restart rounds, evictions,
    replays and blocks of one run."""
    a = c0 * math.log(T)
    st_env = make_state(np.uint64(seed_env))
    st_pol = make_state(np.uint64(seed_pol))
    st_sch = make_state(np.uint64(seed_sch))
    actions = np.empty(T)
    restarts, evictions, replays, blocks = [], 0, 0, 0
    t = 0
    cum = 0.0
    while t < T:                                   # episodes
        m = 1
        while t < T:                               # blocks
            blocks += 1
            tau = t
            bend = min(tau + 8 ** m, T)
            # replay schedule R_{s,d}, drawn at the start of the block
            schedule = {}
            for d in range(1, m):
                for k in range(1, 8 ** (m - d)):
                    s_off = k * 8 ** d
                    if next_double(st_sch) < math.sqrt(8 ** d / s_off):
                        schedule.setdefault(s_off, []).append(d)

            def new_replay(d, start):
                return {"end": start + 8 ** d, "bins": set(range(2 ** d)), "est": [], "seen": []}

            active = {m: new_replay(m, tau)}
            shift = False
            while t < bend:
                for d in [d for d in active if d != m and active[d]["end"] == t]:
                    del active[d]                  # replays that end now
                for d in sorted(schedule.get(t - tau, [])):
                    active[d] = new_replay(d, t)   # replays that start now
                    replays += 1
                depths = sorted(active)
                sets = {d: active[d]["bins"] for d in depths}
                # ---- hierarchical sampling (Algorithm 2)
                cand = sorted(sets[depths[0]])
                r = min(int(next_double(st_pol) * len(cand)), len(cand) - 1)
                bin_, depth = cand[r], depths[0]
                for d in depths[1:]:
                    children = sorted(b for b in sets[d] if (b >> (d - depth)) == bin_)
                    if not children:
                        break
                    r = min(int(next_double(st_pol) * len(children)), len(children) - 1)
                    bin_, depth = children[r], d
                x = (bin_ + next_double(st_pol)) / 2 ** depth
                actions[t] = x
                # ---- reward and regret (the best mean is 1 in every round)
                mu = mean_reward(a_env, peak(centre, amp, cycles, t, T), x)
                y = 1.0 if next_double(st_env) < mu else 0.0
                cum += 1.0 - mu
                # ---- importance-weighted estimates (Eq. (2)) and active-set records
                probs = bin_probabilities(depths, sets)
                for d in depths:
                    v = np.zeros(2 ** d)
                    b = min(int(x * 2 ** d), 2 ** d - 1)   # the bin of depth d containing x
                    if b in sets[d]:
                        assert probs[d][b] > 0.0
                        v[b] = y / probs[d][b]
                    mask = np.zeros(2 ** d, bool)
                    mask[list(sets[d])] = True
                    active[d]["est"].append(v)
                    active[d]["seen"].append(mask)
                # ---- eviction test (rule (*)) against the active sets of this round
                marks = []
                for d in depths:
                    X = np.array(active[d]["est"])
                    n = X.shape[0] - 1             # s2 - S_d for s2 = t
                    if n < 1:
                        continue
                    sums = np.cumsum(X[::-1], axis=0)[::-1][:n]      # sums[o] = sum over [S_d + o, t]
                    alive = np.logical_and.accumulate(np.array(active[d]["seen"])[::-1], axis=0)[::-1][:n]
                    L = (n - np.arange(n)).astype(float)               # s2 - s1
                    thr = a * np.sqrt(np.maximum(L * 2 ** d, 4.0 ** d)) + 4.0 * L / 2 ** d
                    best = np.where(alive, sums, -np.inf).max(axis=1)  # strongest challenger
                    for B in sorted(sets[d]):
                        if np.any(best - sums[:, B] > thr):
                            marks.append((d, B))
                for d, B in marks:                 # apply at the end of the round
                    if B not in active[d]["bins"]:
                        continue
                    evictions += 1
                    for dd in depths:
                        if dd >= d:
                            active[dd]["bins"] = {b for b in active[dd]["bins"]
                                                  if (b >> (dd - d)) != B}
                t += 1
                if not active[m]["bins"]:
                    shift = True
                    break
            if shift:
                restarts.append(t)
                break
            m += 1
    return {"actions": actions, "regret": cum, "restarts": restarts,
            "evictions": evictions, "replays": replays, "blocks": blocks}
