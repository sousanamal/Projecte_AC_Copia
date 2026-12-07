"""Utilitats compartides pels experiments del Bloc A (NO és codi de src/)."""
import json
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[1]
if str(A) not in sys.path:
    sys.path.insert(0, str(A))

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from src.config import RESULTS_DIR


def out_dir(*parts):
    d = RESULTS_DIR.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


def summarize(df, by):
    """Resum per configuració: mitjana i desviació entre folds."""
    g = (df.groupby(by).agg(acc=("acc", "mean"), acc_std=("acc", "std"), f1=("f1", "mean"),
                            n_folds=("acc", "size")).reset_index())
    g["acc_std"] = g.acc_std.fillna(0.0)
    g["acc_se"] = g.acc_std / np.sqrt(g.n_folds)
    return g


def paired(df, key, a, b, col="acc"):
    """Diferència aparellada (mateixos folds) a − b. Els folds no són independents: el criteri
    «supera el soroll» (|mitjana| > 2·EE) és orientatiu, no un test estadístic estricte."""
    pa = df[df[key] == a].set_index("fold")[col]
    pb = df[df[key] == b].set_index("fold")[col]
    d = (pa - pb).dropna()
    n = len(d)
    sd = float(d.std(ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    m = float(d.mean())
    return dict(mean=m, std=sd, se=se, wins=int((d > 0).sum()), ties=int((d == 0).sum()), n=n,
                verdict=("supera el soroll" if (n > 1 and abs(m) > 2 * se) else "dins del soroll"))


def fmt(m, s):
    return f"{m:.3f} ± {s:.3f}"
