"""Partició AGRUPADA PER ARTISTA (train / validation / test) i verificació de fuga."""
import numpy as np
from .config import SEED, SPLIT_FRACTIONS, SPLIT_RESTARTS


def _cost(C, T):
    return float(((C - T) ** 2 / T).sum())


def _greedy(V, order, T):
    C = np.zeros_like(T)
    assign = np.empty(len(V), dtype=int)
    for a in order:
        delta = (((C + V[a]) - T) ** 2 - (C - T) ** 2) / T
        s = int(delta.sum(axis=1).argmin())
        assign[a] = s
        C[s] += V[a]
    return assign, C


def _local_search(V, assign, C, T, max_passes=50):
    S = T.shape[0]
    cur = _cost(C, T)
    for _ in range(max_passes):
        improved = False
        for a in range(len(V)):
            s0 = int(assign[a])
            C[s0] -= V[a]
            costs = []
            for s in range(S):
                C[s] += V[a]
                costs.append(_cost(C, T))
                C[s] -= V[a]
            s1 = int(np.argmin(costs))
            if s1 != s0 and costs[s1] < cur - 1e-12:
                assign[a], cur, improved = s1, costs[s1], True
            else:
                s1 = s0
            C[s1] += V[a]
        if not improved:
            break
    return assign, C, cur


def group_split(y, groups, fractions=SPLIT_FRACTIONS, seed=SEED, restarts=SPLIT_RESTARTS):
    """Reparteix GRUPS (artistes) en conjunts sense compartir artistes."""
    y = np.asarray(y)
    uniq, g_idx = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    n_groups, n_cls = len(uniq), int(y.max()) + 1
    V = np.zeros((n_groups, n_cls))
    np.add.at(V, (g_idx, y), 1)
    N = V.sum(0)
    f = np.asarray(fractions, dtype=float)
    T = f[:, None] * N[None, :]
    size = V.sum(1)

    rng = np.random.default_rng(seed)
    best = None
    for r in range(restarts):
        noise = rng.uniform(0.7, 1.4, n_groups)
        key = -size * (noise if r else 1.0) + rng.uniform(0, 1e-6, n_groups)
        assign, C = _greedy(V, np.argsort(key), T)
        assign, C, cost = _local_search(V, assign, C, T)
        if best is None or cost < best[0]:
            best = (cost, assign.copy(), C.copy())
    cost, assign, C = best
    return assign[g_idx], dict(cost=cost, target=T, counts=C, n_groups=n_groups, group_names=uniq, group_split=assign)


def check_no_leak(split_of_track, groups):
    """Comprova que cap grup (artista) és a més d'un conjunt. Retorna artistes en conflicte (buida = OK)."""
    s = np.asarray(split_of_track)
    g = np.asarray(groups).astype(str)
    bad = []
    for name in np.unique(g):
        if len(np.unique(s[g == name])) > 1:
            bad.append(name)
    return bad
