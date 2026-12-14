"""Avaluació del recomanador: ajust de T / ALPHA a VALIDATION i avaluació final a TEST.

Què és «relevant»? (aproximació, vegeu README)
  Una recomanació és RELEVANT si la cançó recomanada té el MATEIX GÈNERE REAL que la cançó consulta
  (GTZAN només té etiquetes de gènere). Les etiquetes reals de la consulta només s'usen per PUNTUAR, mai per recomanar.
  Com que el gènere és una aproximació del «gust», s'afegeixen dues mesures que no depenen del classificador:
  la similitud acústica mitjana a la consulta i la diversitat de la llista.

Regles anti-fuites:
  · validate()  usa NOMÉS les cançons de VALIDATION com a consultes (catàleg, vocabulari i classificador = train).
  · evaluate_test() usa Test només una vegada, amb els paràmetres ja fixats a config_final.json (o a la configuració).
  · Cap funció d'aquí reentrena res: reben un Recommender ja construït amb train.
"""
import itertools
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

import recomanador as R
from src.boaw import histograms
from src.data import take

ALPHA_GRID = [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]
T_GRID = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 1.0]   # 1.0 ≈ «mai afegir el 2n gènere»
SPACES = [(m, n) for m in ("cosine", "euclidean") for n in ("l1", "l2", "sqrt")]


# ----------------------------------------------------------------------------------- consultes
class QuerySet:
    """Consultes d'una partició (val o test): histogrames BoAW calculats amb el vocabulari de TRAIN,
    probabilitats del classificador de TRAIN i matrius de similitud cap al catàleg (amb memòria cau)."""

    def __init__(self, rec, part):
        assert part in ("val", "test")
        self.rec, self.part = rec, part
        idx = rec.split[part]
        cat_files = set(rec.catalog["files"])
        assert not (cat_files & {rec.files[i] for i in idx}), "Hi ha consultes que són al catàleg (fuita)"
        tracks = take(R.get_tracks(rec.cfg, rec.files), idx)
        self.idx = idx
        self.files = [rec.files[i] for i in idx]
        self.y = rec.y[idx]
        self.H = histograms(tracks, rec.model)
        self.proba = np.vstack([rec.predict_proba(h) for h in self.H])
        self._sim = {}

    def sims(self, metric, norm):
        if (metric, norm) not in self._sim:
            self._sim[(metric, norm)] = R.similarity_matrix(R.transform_repr(self.H, norm), self.rec.cat_repr(norm), metric)
        return self._sim[(metric, norm)]

    def classifier_diagnostics(self, n_genres, T):
        top = self.proba.argmax(1)
        sel = [R.select_genres(p, n_genres, T) for p in self.proba]
        top2 = np.argsort(-self.proba, 1)[:, :2]
        return dict(top1_accuracy=float((top == self.y).mean()),
                    top2_accuracy=float(np.mean([y in t for y, t in zip(self.y, top2)])),
                    mean_max_proba=float(self.proba.max(1).mean()),
                    frac_second_genre_added=float(np.mean([len(s) > 1 for s in sel])),
                    true_genre_in_selected=float(np.mean([y in s for y, s in zip(self.y, sel)])))


# ----------------------------------------------------------------------------------- mètriques
def list_metrics(idx, cat_genre, cat_l1, true_g, n_rel, k, sim_l1_row):
    """Mètriques d'UNA llista recomanada (idx = posicions del catàleg, en ordre de rànquing).
    precision@k = encerts/k · recall@k = encerts/R (R = cançons del mateix gènere al catàleg)
    recall_norm = encerts/min(k,R) · ndcg@k binari (DCG/IDCG amb IDCG de min(k,R) uns)
    diversitat_generes = gèneres distints/k · distancia_intralista = distància cosinus mitjana entre parelles
    similitud_acustica = cosinus mitjà consulta–recomanacions (sobre l'histograma L1, igual per a totes les variants)."""
    g = cat_genre[idx]
    rel = (g == true_g).astype(float)
    hits = rel.sum()
    disc = 1.0 / np.log2(np.arange(2, len(idx) + 2))
    ideal = disc[: int(min(k, n_rel))].sum()
    if len(idx) > 1:
        V = cat_l1[idx]
        V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
        S = V @ V.T
        intra = float(1.0 - S[np.triu_indices(len(idx), 1)].mean())
    else:
        intra = 0.0
    return dict(precision=hits / k, recall=hits / n_rel, recall_norm=hits / min(k, n_rel),
                ndcg=float((rel * disc).sum() / ideal), diversitat_generes=len(set(g)) / k,
                distancia_intralista=intra, similitud_acustica=float(sim_l1_row[idx].mean()), n_retornades=len(idx))


METRIC_COLS = ["precision", "recall", "recall_norm", "ndcg", "diversitat_generes", "distancia_intralista", "similitud_acustica"]


def run_method(Q, k, mode, alpha, scaling, metric, norm, T, n_genres):
    """Aplica una variant a TOTES les consultes de Q. mode: 'all' (sense classificador: KNN sobre tot el catàleg)
    o 'genres' (classificador + gèneres candidats). Retorna un DataFrame amb una fila per consulta."""
    rec = Q.rec
    sim, dist = Q.sims(metric, norm)
    sim_l1, _ = Q.sims("cosine", "l1")
    rows = []
    for i in range(len(Q.y)):
        sel = None if mode == "all" else R.select_genres(Q.proba[i], n_genres, T)
        idx, *_ = R.rank_candidates(sim[i], dist[i], rec.cat_genre, Q.proba[i], sel, alpha, scaling, k)
        n_rel = int((rec.cat_genre == Q.y[i]).sum())
        rows.append(list_metrics(idx, rec.cat_genre, rec.cat_repr("l1"), Q.y[i], n_rel, k, sim_l1[i]))
    return pd.DataFrame(rows)


def summarize(name, df, base=None):
    """Mitjana ± error estàndard (std/√n) de cada mètrica. Si es dona `base` (DataFrame de la línia base),
    afegeix la diferència aparellada de NDCG i precisió respecte a la base (± error estàndard de la diferència)."""
    n = len(df)
    out = {"variant": name, "n_consultes": n}
    for c in METRIC_COLS:
        out[c] = df[c].mean()
        out[c + "_se"] = df[c].std(ddof=1) / np.sqrt(n)
    if base is not None:
        for c in ("precision", "ndcg"):
            d = df[c].values - base[c].values
            out[f"d_{c}_vs_base"] = d.mean()
            out[f"d_{c}_vs_base_se"] = d.std(ddof=1) / np.sqrt(n)
    return out


def variants(cfg, T, alpha, scaling, metric, norm):
    """Variants que es comparen (enunciat, secció d'avaluació). Retorna {nom: kwargs de run_method}."""
    ng = cfg["N_GENRES"]
    base = dict(scaling=scaling, metric=metric, norm=norm, T=T)
    v = {
        "0_base_sense_classificador (KNN tot el catàleg)": dict(base, mode="all", alpha=1.0, n_genres=1),
        "1_Top1_nomes_similitud": dict(base, mode="genres", alpha=1.0, n_genres=1),
        f"2_Top1+Top2_nomes_similitud (T={T})": dict(base, mode="genres", alpha=1.0, n_genres=ng),
        f"3_Top1_combinat (alpha={alpha})": dict(base, mode="genres", alpha=alpha, n_genres=1),
        f"4_Top1+Top2_combinat (T={T}, alpha={alpha})  <- SISTEMA": dict(base, mode="genres", alpha=alpha, n_genres=ng),
    }
    for a in ALPHA_GRID:
        v[f"5_alpha={a}  (Top1+Top2, T={T})"] = dict(base, mode="genres", alpha=a, n_genres=ng)
    return v


def compare_table(Q, cfg, k, T, alpha, scaling, metric, norm):
    var = variants(cfg, T, alpha, scaling, metric, norm)
    dfs = {n: run_method(Q, k, **kw) for n, kw in var.items()}
    base = dfs["0_base_sense_classificador (KNN tot el catàleg)"]
    return pd.DataFrame([summarize(n, d, None if n.startswith("0_") else base) for n, d in dfs.items()])


# ----------------------------------------------------------------------------------- validació
def validate(rec, tune_space=True, verbose=True):
    """Ajusta a VALIDATION (cap cançó de Test): (1) espai de distància, (2) llindar T, ALPHA i escalat de la similitud.
    Criteri: NDCG@K mitjà (desempat: precisió@K). Desa taules a results/ i els valors triats a results/config_final.json."""
    cfg = rec.cfg
    k = cfg["N_RECOMMENDATIONS"]
    Q = QuerySet(rec, "val")
    out = R.paths(cfg)["results"]
    out.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **kw: None)

    # (1) espai de distància: es tria amb la línia base SENSE classificador (no depèn de T ni d'ALPHA)
    spaces = SPACES if tune_space else [(cfg["DISTANCE_METRIC"], cfg["BOAW_NORM"])]
    rows = []
    for m, n in spaces:
        d = run_method(Q, k, "all", 1.0, "none", m, n, None, 1)
        rows.append(dict(metric=m, norm=n, precision=d.precision.mean(), ndcg=d.ndcg.mean()))
    sp = pd.DataFrame(rows).sort_values(["ndcg", "precision"], ascending=False)
    # la configuració per defecte (cosinus + L1) es manté tret que un altre espai guanyi de més de 1 error estàndard
    best_m, best_n = sp.iloc[0].metric, sp.iloc[0].norm
    dflt = (cfg["DISTANCE_METRIC"], cfg["BOAW_NORM"])
    if tune_space and (best_m, best_n) != dflt:
        a = run_method(Q, k, "all", 1.0, "none", best_m, best_n, None, 1).ndcg.values
        b = run_method(Q, k, "all", 1.0, "none", *dflt, None, 1).ndcg.values
        if (a - b).mean() < (a - b).std(ddof=1) / np.sqrt(len(a)):
            best_m, best_n = dflt
    sp.to_csv(out / f"validacio_espai_{rec.cfp}.csv", index=False)
    say(f"[validate] Espai de distància triat: {best_m} + {best_n}")
    say(sp.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # (2) graella T × ALPHA × escalat
    rows = []
    for T, a, sc in itertools.product(T_GRID, ALPHA_GRID, ("none", "minmax")):
        d = run_method(Q, k, "genres", a, sc, best_m, best_n, T, cfg["N_GENRES"])
        rows.append(dict(T=T, alpha=a, scaling=sc, precision=d.precision.mean(), ndcg=d.ndcg.mean(),
                         ndcg_se=d.ndcg.std(ddof=1) / np.sqrt(len(d)), recall_norm=d.recall_norm.mean(),
                         diversitat_generes=d.diversitat_generes.mean(), similitud_acustica=d.similitud_acustica.mean()))
    grid = pd.DataFrame(rows)
    grid.to_csv(out / f"validacio_graella_{rec.cfp}.csv", index=False)
    best = grid.sort_values(["ndcg", "precision"], ascending=False).iloc[0]
    # alpha=1 i alpha=0 donen T irrellevants en part; es manté el primer guanyador del ordre (determinista)
    say("[validate] Millors 8 combinacions (NDCG@K a validation):")
    say(grid.sort_values(["ndcg", "precision"], ascending=False).head(8).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    final = dict(vocab_fp=rec.vfp, classifier_fp=rec.cfp, SECOND_GENRE_THRESHOLD=float(best["T"]), ALPHA=float(best["alpha"]),
                 SIMILARITY_SCALING=str(best["scaling"]), DISTANCE_METRIC=best_m, BOAW_NORM=best_n,
                 validation_ndcg=float(best["ndcg"]), validation_ndcg_se=float(best["ndcg_se"]),
                 validation_precision=float(best["precision"]), n_validation_queries=int(len(Q.y)),
                 classifier=cfg["CLASSIFIER"], classifier_params=cfg["CLASSIFIER_PARAMS"], k=k,
                 nota="Triat NOMÉS amb VALIDATION. Diferències petites entre combinacions són dins del soroll (vegeu *_se).")
    p = out / "config_final.json"
    if p.exists():                                                  # no sobreescriure resultats anteriors
        old = json.loads(p.read_text())
        shutil.copy(p, out / f"config_final_{old.get('classifier_fp', 'antic')}.json")
    p.write_text(json.dumps(final, indent=2, ensure_ascii=False))

    # taula comparativa de variants sobre validation (amb els paràmetres triats)
    comp = compare_table(Q, cfg, k, final["SECOND_GENRE_THRESHOLD"], final["ALPHA"], final["SIMILARITY_SCALING"], best_m, best_n)
    comp.to_csv(out / f"validacio_variants_{rec.cfp}.csv", index=False)
    diag = Q.classifier_diagnostics(cfg["N_GENRES"], final["SECOND_GENRE_THRESHOLD"])
    (out / f"validacio_classificador_{rec.cfp}.json").write_text(json.dumps(diag, indent=2))
    say(f"[validate] Classificador sobre validation: {diag}")
    say(f"[validate] Desat {p}")
    return final, comp, grid


# ----------------------------------------------------------------------------------- test final
def evaluate_test(rec, n_examples_per_case=1, verbose=True):
    """Avaluació FINAL sobre Test amb els paràmetres de Recommender (ja ajustats a validation). No ajusta res."""
    cfg = rec.cfg
    if cfg["SECOND_GENRE_THRESHOLD"] is None:
        raise RuntimeError("Cal fixar T abans d'avaluar Test: executeu 'validate' (o poseu SECOND_GENRE_THRESHOLD).")
    k, T, a = cfg["N_RECOMMENDATIONS"], cfg["SECOND_GENRE_THRESHOLD"], cfg["ALPHA"]
    Q = QuerySet(rec, "test")
    out = R.paths(cfg)["results"]
    out.mkdir(parents=True, exist_ok=True)
    comp = compare_table(Q, cfg, k, T, a, cfg["SIMILARITY_SCALING"], cfg["DISTANCE_METRIC"], cfg["BOAW_NORM"])
    comp.to_csv(out / f"test_variants_{rec.cfp}.csv", index=False)
    diag = Q.classifier_diagnostics(cfg["N_GENRES"], T)
    diag.update(T=T, alpha=a, tuned_on_validation=rec.tuned is not None)
    (out / f"test_classificador_{rec.cfp}.json").write_text(json.dumps(diag, indent=2))
    # per gènere (sistema final)
    d = run_method(Q, k, "genres", a, cfg["SIMILARITY_SCALING"], cfg["DISTANCE_METRIC"], cfg["BOAW_NORM"], T, cfg["N_GENRES"])
    d["genere"] = [rec.genres[g] for g in Q.y]
    d.groupby("genere")[["precision", "ndcg", "diversitat_generes", "similitud_acustica"]].mean().to_csv(
        out / f"test_per_genere_{rec.cfp}.csv")
    qualitative(rec, Q, out / f"test_qualitatiu_{rec.cfp}.md", n_examples_per_case)
    if verbose:
        print(comp.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        print(diag)
    return comp, diag


def qualitative(rec, Q, path, n_per_case=1):
    """Exemples qualitatius de Test escollits amb REGLES (no llistes fixes): la 1a cançó de test de cada gènere, i els
    primers casos de: segon gènere afegit amb Top-1 correcte, Top-1 erroni amb el gènere real recuperat pel 2n gènere,
    Top-1 erroni sense recuperar-lo. El gènere real només s'escriu per valorar el resultat."""
    cfg = rec.cfg
    T = cfg["SECOND_GENRE_THRESHOLD"]
    top = Q.proba.argmax(1)
    sel = [R.select_genres(p, cfg["N_GENRES"], T) for p in Q.proba]
    chosen = []                                                   # (etiqueta, índex de consulta)
    seen = set()
    for i, g in enumerate(Q.y):
        if g not in seen:
            seen.add(g)
            chosen.append((f"primera cançó de test del gènere {rec.genres[g]}", i))
    rules = [("segon gènere afegit i Top-1 correcte", lambda i: len(sel[i]) > 1 and top[i] == Q.y[i]),
             ("Top-1 erroni però el gènere real és entre els seleccionats", lambda i: top[i] != Q.y[i] and Q.y[i] in sel[i]),
             ("Top-1 erroni i el gènere real NO és entre els seleccionats", lambda i: Q.y[i] not in sel[i])]
    for label, f in rules:
        hits = [i for i in range(len(Q.y)) if f(i)][:n_per_case]
        chosen += [(label, i) for i in hits]
    L = ["# Avaluació qualitativa (Test)", "",
         f"Configuració: T={T}, ALPHA={cfg['ALPHA']}, distància={cfg['DISTANCE_METRIC']}/{cfg['BOAW_NORM']}, "
         f"escalat={cfg['SIMILARITY_SCALING']}, classificador={cfg['CLASSIFIER']}. Casos triats per regla, no a mà.", ""]
    for label, i in chosen:
        res = rec.recommend_vector(Q.H[i], name=Q.files[i], proba=Q.proba[i], exclude_files={Path(Q.files[i]).name})
        n_ok = sum(r["genre"] == rec.genres[Q.y[i]] for r in res["recommendations"])
        L += [f"## {Q.files[i]} — {label}", "", f"Gènere real (només per valorar): **{rec.genres[Q.y[i]]}** · "
              f"recomanacions del mateix gènere: {n_ok}/{len(res['recommendations'])}", "", "```", R.format_result(res), "```", ""]
    path.write_text("\n".join(L))
