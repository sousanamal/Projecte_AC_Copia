"""Partició AGRUPADA PER ARTISTA (train / validation / test).

Problema: si cançons del mateix artista són a train i a validation/test, el model pot reconèixer l'artista
(producció, mastering, veu...) i no el gènere, i l'accuracy surt inflada.

Solució: l'UNITAT que es reparteix és l'artista, no la pista. Tots els temes d'un artista van al mateix
conjunt. Com que els artistes tenen mides molt diferents (de 1 a 68 pistes) i volem 70/15/15 de PISTES
(com al Bloc A) i la mateixa proporció de gèneres a cada conjunt, es resol com un petit problema
d'assignació:

  cost = Σ_{conjunt, gènere} (pistes − pistes_objectiu)² / pistes_objectiu     (tipus khi-quadrat)

  1. Greedy aleatoritzat: artistes de més a menys pistes (amb soroll aleatori a l'ordre), cadascun al conjunt
     que menys fa pujar el cost. Els artistes grans fixen l'esquema i els d'una sola pista «omplen» els forats.
  2. Es repeteix `restarts` vegades i s'hi aplica una cerca local (moure un artista de conjunt si baixa el cost).
  3. Es queda la millor. Tot és determinista per a una `seed` donada.

No és estratificat «exacte» per gènere (amb artistes grans és impossible), però la desviació és de pocs clips.
Els 7 artistes de FMA amb pistes a dos gèneres es tracten com un únic grup (la pista conserva el seu gènere)."""
import numpy as np

from .config import SEED, SPLIT_FRACTIONS, SPLIT_NAMES, SPLIT_RESTARTS


def _cost(C, T):
    return float(((C - T) ** 2 / T).sum())


def _greedy(V, order, T):
    S = T.shape[0]
    C = np.zeros_like(T)
    assign = np.empty(len(V), dtype=int)
    for a in order:
        # increment de cost si l'artista `a` va a cada conjunt s (vectoritzat sobre s)
        delta = (((C + V[a]) - T) ** 2 - (C - T) ** 2) / T
        s = int(delta.sum(axis=1).argmin())
        assign[a] = s
        C[s] += V[a]
    return assign, C


def _local_search(V, assign, C, T, max_passes=50):
    """Mou un artista a un altre conjunt mentre això faci baixar el cost."""
    S = T.shape[0]
    cur = _cost(C, T)
    for _ in range(max_passes):
        improved = False
        for a in range(len(V)):
            s0 = int(assign[a])
            C[s0] -= V[a]                                            # treu l'artista i prova cada conjunt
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
    """Reparteix GRUPS (artistes) en conjunts.

    y      : (n,) etiqueta de gènere (enter) de cada pista
    groups : (n,) identificador d'artista de cada pista (qualsevol valor «hashable»)
    Retorna (split_of_track, info): split_of_track[i] ∈ {0,1,2} = (train, val, test) de la pista i."""
    y = np.asarray(y)
    uniq, g_idx = np.unique(np.asarray(groups).astype(str), return_inverse=True)
    n_groups, n_cls = len(uniq), int(y.max()) + 1
    V = np.zeros((n_groups, n_cls))                                  # pistes de cada gènere de cada artista
    np.add.at(V, (g_idx, y), 1)
    N = V.sum(0)                                                     # pistes totals per gènere
    f = np.asarray(fractions, dtype=float)
    T = f[:, None] * N[None, :]                                      # objectiu: conjunt × gènere
    size = V.sum(1)

    rng = np.random.default_rng(seed)
    best = None
    for r in range(restarts):
        noise = rng.uniform(0.7, 1.4, n_groups)                      # ordre «gairebé» per mida; r=0 és l'ordre pur
        key = -size * (noise if r else 1.0) + rng.uniform(0, 1e-6, n_groups)
        assign, C = _greedy(V, np.argsort(key), T)
        assign, C, cost = _local_search(V, assign, C, T)
        if best is None or cost < best[0]:
            best = (cost, assign.copy(), C.copy())
    cost, assign, C = best
    return assign[g_idx], dict(cost=cost, target=T, counts=C, n_groups=n_groups, group_names=uniq, group_split=assign)


def check_no_leak(split_of_track, groups):
    """Comprova que cap grup (artista) és a més d'un conjunt. Retorna la llista d'artistes en conflicte (buida = OK)."""
    s = np.asarray(split_of_track)
    g = np.asarray(groups).astype(str)
    bad = []
    for name in np.unique(g):
        if len(np.unique(s[g == name])) > 1:
            bad.append(name)
    return bad
