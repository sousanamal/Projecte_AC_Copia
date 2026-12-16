"""Mètriques, intervals de confiança, bootstrap, confiança de l'SVM i anàlisi acústica dels errors.

Només treballa amb PREDICCIONS ja fetes: res d'aquí reentrena ni modifica el model, i el CSV
features_30_sec.csv s'usa exclusivament per descriure els errors a posteriori."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

import settings as S


# ======================================================================================
# A. Mètriques, IC i bootstrap
# ======================================================================================
def compute_metrics(y_true, y_pred, genres):
    """Accuracy, precision/recall/F1 macro i weighted, classification report i nombre de pistes."""
    out = {"n_pistes": int(len(y_true)), "accuracy": float(accuracy_score(y_true, y_pred))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        out.update({f"precision_{avg}": float(p), f"recall_{avg}": float(r), f"f1_{avg}": float(f)})
    rep = classification_report(y_true, y_pred, labels=np.arange(len(genres)), target_names=list(genres),
                                output_dict=True, zero_division=0)
    return out, pd.DataFrame(rep).T


def wilson_ci(k, n, alpha=S.ALPHA):
    """IC de Wilson per a una proporció (més fiable que el normal amb n petita)."""
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return float(centre - half), float(centre + half)


def clopper_pearson_ci(k, n, alpha=S.ALPHA):
    """IC exacte (Clopper-Pearson): conservador."""
    lo = 0.0 if k == 0 else stats.beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def bootstrap_accuracy(y_true, y_pred, n_boot=S.N_BOOTSTRAP, seed=S.SEED, alpha=S.ALPHA):
    """Bootstrap de les PARELLES (etiqueta real, predicció): no reentrena res.
    Retorna la mitjana, l'IC per percentils (2,5 / 97,5) i les rèpliques."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    correct = (np.asarray(y_true) == np.asarray(y_pred)).astype(np.float64)
    idx = rng.integers(0, n, size=(n_boot, n))
    acc = correct[idx].mean(axis=1)
    lo, hi = np.percentile(acc, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"n_boot": int(n_boot), "seed": int(seed), "mean": float(acc.mean()), "std": float(acc.std(ddof=1)),
            "ci_low": float(lo), "ci_high": float(hi)}, acc


def accuracy_summary(y_true, y_pred):
    n = len(y_true)
    k = int((np.asarray(y_true) == np.asarray(y_pred)).sum())
    acc = k / n
    return {"n": n, "correctes": k, "accuracy": acc, "error_estandard_binomial": float(np.sqrt(acc * (1 - acc) / n)),
            "wilson_low": wilson_ci(k, n)[0], "wilson_high": wilson_ci(k, n)[1],
            "clopper_pearson_low": clopper_pearson_ci(k, n)[0], "clopper_pearson_high": clopper_pearson_ci(k, n)[1]}


def load_cv_reference(path=S.CV_SEARCH_CSV):
    """Resultats de CV (5 folds, train+validation) de LA MATEIXA configuració SVM (C=100, gamma_f=0.03).
    Es llegeixen de l'escombrat de W4; si la fila no hi és, s'atura (no s'inventa res)."""
    df = pd.read_csv(path)
    row = df[(df["model"] == "svm") & np.isclose(df["C"].astype(float), S.SVM["C"])
             & np.isclose(df["gamma_f"].astype(float), S.SVM["gamma_f"])]
    if len(row) != 1:
        raise RuntimeError(f"No trobo (o és ambigua) la fila SVM C={S.SVM['C']}, gamma_f={S.SVM['gamma_f']} a {path}")
    r = row.iloc[0]
    folds = [float(x) for x in str(r["fold_accuracies"]).split(";")]
    return {"accuracy_mitjana": float(r["accuracy_cv"]), "std_folds": float(r["accuracy_std_folds"]),
            "min_fold": float(r["accuracy_min_fold"]), "max_fold": float(r["accuracy_max_fold"]),
            "macro_f1_mitjana": float(r["macro_f1_cv"]), "accuracy_per_fold": folds,
            "font": str(path.relative_to(S.REPO_ROOT))}


def generalization_table(cv, val_sum, test_sum, boot):
    """Taula CV / validation / test + diferències (amb error estàndard orientatiu)."""
    se_diff_vt = float(np.sqrt(val_sum["error_estandard_binomial"] ** 2 + test_sum["error_estandard_binomial"] ** 2))
    rows = [
        {"conjunt": "CV (5 folds, mitjana)", "n": 849, "accuracy": cv["accuracy_mitjana"],
         "ic_low": cv["min_fold"], "ic_high": cv["max_fold"], "ic_tipus": "mín–màx dels folds"},
        {"conjunt": "Validation (train→val)", "n": val_sum["n"], "accuracy": val_sum["accuracy"],
         "ic_low": val_sum["wilson_low"], "ic_high": val_sum["wilson_high"], "ic_tipus": "Wilson 95%"},
        {"conjunt": "Test", "n": test_sum["n"], "accuracy": test_sum["accuracy"],
         "ic_low": boot["ci_low"], "ic_high": boot["ci_high"], "ic_tipus": "bootstrap percentils 95%"},
    ]
    diffs = {"test_menys_validation": test_sum["accuracy"] - val_sum["accuracy"],
             "test_menys_cv_mitjana": test_sum["accuracy"] - cv["accuracy_mitjana"],
             "validation_menys_cv_mitjana": val_sum["accuracy"] - cv["accuracy_mitjana"],
             "error_estandard_dif_val_test": se_diff_vt,
             "z_orientatiu_val_test": (test_sum["accuracy"] - val_sum["accuracy"]) / se_diff_vt}
    return pd.DataFrame(rows), diffs


def confusion_counts(y_true, y_pred, n_classes):
    return confusion_matrix(y_true, y_pred, labels=np.arange(n_classes))


def row_normalize(cm):
    cm = cm.astype(float)
    s = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, s, out=np.zeros_like(cm), where=s > 0)


def top_confusions(cm, genres):
    rows = []
    for i in range(len(genres)):
        for j in range(len(genres)):
            if i != j and cm[i, j]:
                rows.append({"real": genres[i], "predit": genres[j], "casos": int(cm[i, j]),
                             "fraccio_de_la_classe_real": float(cm[i, j] / cm[i].sum())})
    return pd.DataFrame(rows).sort_values("casos", ascending=False).reset_index(drop=True) if rows else \
        pd.DataFrame(columns=["real", "predit", "casos", "fraccio_de_la_classe_real"])


def compare_confusions(cm_val, cm_test, genres):
    """Confusions que apareixen / desapareixen entre validation i test (comptes absoluts de pistes)."""
    v, t = top_confusions(cm_val, genres), top_confusions(cm_test, genres)
    m = v.merge(t, on=["real", "predit"], how="outer", suffixes=("_val", "_test")).fillna(0)
    m["casos_val"] = m["casos_val"].astype(int)
    m["casos_test"] = m["casos_test"].astype(int)
    m["estat"] = np.select([(m.casos_val > 0) & (m.casos_test > 0), (m.casos_val > 0), (m.casos_test > 0)],
                           ["als dos", "només validation", "només test"], default="cap")
    return m.sort_values(["casos_test", "casos_val"], ascending=False).reset_index(drop=True)


# ======================================================================================
# C. Confiança: marges de decisió de l'SVM
# ======================================================================================
def decision_measures(clf, H):
    """Mesures de confiança RELATIVA (no són probabilitats calibrades) per a un SVC multiclasse.

    SVC entrena internament un classificador un-contra-un (OvO) per cada parella de classes (45 amb 10 gèneres).
    · decision_function_shape='ovr' (per defecte) NO és un marge geomètric: és el nombre de VOTS OvO de cada classe
      més un terme de confiança en (-1/3, 1/3) que només desempata. Per això la part entera de l'ovr és el recompte de vots.
    · Aquí es calculen: marge_ovr = ovr(1r) - ovr(2n); vots; i els marges OvO signats de la classe predita
      (positiu = guanya el duel; com més gran, més lluny de l'hiperplà)."""
    Z = clf[:-1].transform(H)
    svc = clf[-1]
    n_cls = len(svc.classes_)
    ovr = svc.decision_function(Z)
    prev = svc.decision_function_shape
    try:
        svc.decision_function_shape = "ovo"
        ovo = svc.decision_function(Z)
    finally:
        svc.decision_function_shape = prev
    pred = svc.predict(Z)
    pairs = [(i, j) for i in range(n_cls) for j in range(i + 1, n_cls)]
    votes = np.zeros((len(Z), n_cls))
    for k, (i, j) in enumerate(pairs):
        votes[ovo[:, k] >= 0, i] += 1
        votes[ovo[:, k] < 0, j] += 1
    if not np.all(np.round(ovr) == votes):                         # comprovació interna de la interpretació
        raise RuntimeError("La interpretació OvO de decision_function no coincideix amb l'ovr de scikit-learn")
    pos = {c: i for i, c in enumerate(svc.classes_)}
    pi = np.array([pos[c] for c in pred])
    duel_pred = np.zeros((len(Z), n_cls - 1))
    for n in range(len(Z)):
        c, vals = pi[n], []
        for k, (i, j) in enumerate(pairs):
            if i == c:
                vals.append(ovo[n, k])
            elif j == c:
                vals.append(-ovo[n, k])
        duel_pred[n] = vals
    s_ovr = np.sort(ovr, axis=1)[:, ::-1]
    s_votes = np.sort(votes, axis=1)[:, ::-1]
    return pd.DataFrame({
        "marge_ovr": s_ovr[:, 0] - s_ovr[:, 1],                    # diferència 1r - 2n (inclou desempat per confiança)
        "marge_vots": s_votes[:, 0] - s_votes[:, 1],               # diferència de vots OvO (enter, 0..9)
        "vots_predita": votes[np.arange(len(Z)), pi],
        "marge_ovo_min": duel_pred.min(axis=1),                    # pitjor duel de la classe predita
        "marge_ovo_mitja": duel_pred.mean(axis=1),
        "argmax_ovr_coincideix": np.argmax(ovr, axis=1) == pi,     # (pot diferir en empats de vots)
    })


def auc_correct_vs_error(margin, correct):
    """P(marge d'un encert > marge d'un error) (AUC de Mann-Whitney). 0.5 = el marge no distingeix."""
    a, b = margin[correct], margin[~correct]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(u / (len(a) * len(b)))


def confidence_analysis(df, genres, margin_col="marge_ovr"):
    """df: prediccions de test amb `correcte` i les columnes de marge. Retorna resum, taula per gènere i cobertura."""
    m, ok = df[margin_col].to_numpy(), df["correcte"].to_numpy()
    thr = float(np.median(m[ok])) if ok.any() else float("nan")    # llindar descriptiu: mediana dels marges dels encerts
    summary = {
        "mesura": margin_col,
        "marge_mitja_encerts": float(m[ok].mean()), "marge_mitja_errors": float(m[~ok].mean()) if (~ok).any() else None,
        "marge_mediana_encerts": float(np.median(m[ok])),
        "marge_mediana_errors": float(np.median(m[~ok])) if (~ok).any() else None,
        "auc_encert_vs_error": auc_correct_vs_error(m, ok),
        "llindar_confiança_alta": thr,
        "errors_amb_confiança_alta": int(((~ok) & (m >= thr)).sum()),
        "errors_totals": int((~ok).sum()),
    }
    if (~ok).sum() >= 2 and ok.sum() >= 2:
        summary["mannwhitney_p"] = float(stats.mannwhitneyu(m[ok], m[~ok], alternative="two-sided").pvalue)
    g = df.groupby("real").agg(n=("correcte", "size"), accuracy=("correcte", "mean"),
                               marge_mitja=(margin_col, "mean"), marge_mediana=(margin_col, "median"),
                               marge_mitja_errors=(margin_col, lambda s: s[~df.loc[s.index, "correcte"]].mean()))
    g = g.reindex(list(genres)).reset_index()
    order = np.argsort(-m)                                         # cobertura: accuracy dels X% més segurs
    cov = []
    for q in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
        kk = max(1, int(round(q * len(m))))
        cov.append({"cobertura": q, "n": kk, "accuracy": float(ok[order[:kk]].mean())})
    return summary, g, pd.DataFrame(cov)


# ======================================================================================
# B.2 / D. Anàlisi acústica amb features_30_sec.csv (només descriptiva)
# ======================================================================================
def load_features(path=S.FEATURES_CSV):
    if not path.exists():
        raise FileNotFoundError(f"No trobo {path}. Posa features_30_sec.csv a data/ o usa --features-csv.")
    return pd.read_csv(path)


def feature_columns(feat):
    return [c for c in feat.columns if c not in S.NON_FEATURE_COLUMNS and pd.api.types.is_numeric_dtype(feat[c])]


def match_with_features(pred_df, feat, project_files):
    """Uneix les prediccions amb el CSV PER NOM DE FITXER (mai per ordre) i fa totes les comprovacions."""
    chk = {"files_csv": int(len(feat)), "nom_csv_unic": bool(feat["filename"].is_unique),
           "duplicats_csv": int(feat["filename"].duplicated().sum())}
    base = pred_df["fitxer"].str.split("/").str[-1]
    merged = pred_df.assign(filename=base).merge(feat, on="filename", how="left", validate="one_to_one", indicator=True)
    chk["pistes_test"] = int(len(pred_df))
    chk["pistes_test_absents_al_csv"] = int((merged["_merge"] != "both").sum())
    if chk["pistes_test_absents_al_csv"]:
        raise RuntimeError(f"{chk['pistes_test_absents_al_csv']} pistes de test no són al CSV: {merged.loc[merged['_merge'] != 'both', 'filename'].tolist()}")
    mism = merged["label"] != merged["real"]
    chk["etiqueta_csv_diferent_del_genere_real"] = int(mism.sum())
    if mism.any():
        raise RuntimeError(f"label del CSV ≠ gènere real en {int(mism.sum())} pistes: {merged.loc[mism, 'filename'].tolist()}")
    proj = {f.split("/")[-1] for f in project_files}
    chk["pistes_del_projecte_absents_al_csv"] = sorted(proj - set(feat["filename"]))
    chk["pistes_del_csv_fora_del_projecte"] = sorted(set(feat["filename"]) - proj)   # p. ex. les descartades per la neteja
    return merged.drop(columns="_merge"), chk


def _zmatrix(feat, cols):
    mu, sd = feat[cols].mean(), feat[cols].std(ddof=0).replace(0, 1.0)
    return ((feat[cols] - mu) / sd).to_numpy(), feat["label"].to_numpy(), feat["filename"].to_numpy()


def _centroid(Z, labels, names, genre, exclude=()):
    keep = (labels == genre) & ~np.isin(names, list(exclude))
    return np.median(Z[keep], axis=0)


def acoustic_distances(feat, cols, songs):
    """Per a cada pista de `songs` (DataFrame amb filename, real, predit): distància euclidiana (característiques
    estandarditzades) al centroide (mediana) del gènere real i del predit, EXCLOENT la pròpia pista del centroide."""
    Z, labels, names = _zmatrix(feat, cols)
    pos = {n: i for i, n in enumerate(names)}
    out = []
    for r in songs.itertuples():
        z = Z[pos[r.filename]]
        ca = _centroid(Z, labels, names, r.real, exclude=[r.filename])
        cb = _centroid(Z, labels, names, r.predit, exclude=[r.filename])
        out.append((float(np.linalg.norm(z - ca)), float(np.linalg.norm(z - cb))))
    d = pd.DataFrame(out, columns=["dist_real", "dist_predit"], index=songs.index)
    d["proximitat_al_predit"] = d["dist_real"] - d["dist_predit"]  # > 0: més a prop del gènere predit que del real
    return d


def genre_self_distance_percentile(feat, cols, filename, genre):
    """Percentil de la distància al centroide del propi gènere dins de les pistes d'aquest gènere (alt = atípica)."""
    Z, labels, names = _zmatrix(feat, cols)
    idx = np.where(labels == genre)[0]
    dist = []
    for i in idx:
        c = np.median(Z[[j for j in idx if j != i]], axis=0)
        dist.append(np.linalg.norm(Z[i] - c))
    dist = np.array(dist)
    mine = dist[list(names[idx]).index(filename)]
    return float((dist < mine).mean() * 100)


def feature_discrimination(feat, cols, a, b, exclude=()):
    """AUC (Mann-Whitney) per característica entre el gènere a i el b, només amb etiquetes de gènere
    (mai amb l'encert/error). |AUC-0.5| gran = la característica separa bé els dos gèneres."""
    fa = feat[(feat.label == a) & ~feat.filename.isin(exclude)]
    fb = feat[feat.label == b]
    rows = []
    for c in cols:
        u = stats.mannwhitneyu(fa[c], fb[c], alternative="two-sided").statistic
        auc = u / (len(fa) * len(fb))
        rows.append({"caracteristica": c, "auc_a_vs_b": float(auc), "separacio": float(abs(auc - 0.5) * 2)})
    return pd.DataFrame(rows).sort_values("separacio", ascending=False).reset_index(drop=True)


def pair_analysis(test_df, feat, cols, genres, min_cases=S.MIN_CONFUSION_CASES):
    """Per a cada confusió real->predit del test: compara errors, encerts del mateix gènere, i els dos gèneres de referència.
    test_df: prediccions de test ja unides amb el CSV (columnes real, predit, correcte, filename + característiques)."""
    errors = test_df[~test_df["correcte"]]
    counts = errors.groupby(["real", "predit"]).size().sort_values(ascending=False)
    pair_rows, feat_rows = [], []
    for (a, b), n_err in counts.items():
        err = errors[(errors.real == a) & (errors.predit == b)]
        ok_a = test_df[(test_df.real == a) & test_df["correcte"]]
        excl = err.filename.tolist()
        disc = feature_discrimination(feat, cols, a, b, exclude=excl)
        ref_a = feat[(feat.label == a) & ~feat.filename.isin(excl)]
        ref_b = feat[feat.label == b]
        dist_err = acoustic_distances(feat, cols, err[["filename", "real", "predit"]])
        ok_a_pairs = ok_a[["filename"]].assign(real=a, predit=b)
        dist_ok = acoustic_distances(feat, cols, ok_a_pairs) if len(ok_a) else pd.DataFrame(columns=["proximitat_al_predit"])
        ref_pairs = ref_a[["filename"]].assign(real=a, predit=b)
        dist_ref = acoustic_distances(feat, cols, ref_pairs)
        pair_rows.append({
            "real": a, "predit": b, "n_errors": int(n_err), "relevant": bool(n_err >= min_cases),
            "n_encerts_mateix_genere_test": int(len(ok_a)), "n_ref_real": int(len(ref_a)), "n_ref_predit": int(len(ref_b)),
            "frac_errors_mes_aprop_del_predit": float((dist_err.proximitat_al_predit > 0).mean()),
            "frac_encerts_test_mes_aprop_del_predit": float((dist_ok.proximitat_al_predit > 0).mean()) if len(ok_a) else np.nan,
            "frac_ref_real_mes_aprop_del_predit": float((dist_ref.proximitat_al_predit > 0).mean()),
            "proximitat_mediana_errors": float(dist_err.proximitat_al_predit.median()),
            "proximitat_mediana_encerts_test": float(dist_ok.proximitat_al_predit.median()) if len(ok_a) else np.nan,
            "percentil_atipicitat_mediana_errors": float(np.median([
                genre_self_distance_percentile(feat, cols, f, a) for f in err.filename])),
        })
        for r in disc.itertuples():
            c = r.caracteristica
            ma, mb = ref_a[c].median(), ref_b[c].median()
            me, mo = err[c].median(), (ok_a[c].median() if len(ok_a) else np.nan)
            span = mb - ma
            pos_rel = (me - ma) / span if span != 0 else np.nan      # 0 = com la mediana del real, 1 = com la del predit
            mid = (ma + mb) / 2
            side_b = ((err[c] > mid) if span > 0 else (err[c] < mid)).mean() if span != 0 else np.nan
            feat_rows.append({"real": a, "predit": b, "caracteristica": c, "separacio_generes": r.separacio,
                              "mediana_ref_real": ma, "mediana_ref_predit": mb, "mediana_errors": me,
                              "mediana_encerts_mateix_genere_test": mo, "posicio_relativa_errors": pos_rel,
                              "frac_errors_del_costat_del_predit": side_b})
    return pd.DataFrame(pair_rows), pd.DataFrame(feat_rows)


def top_features_for_pair(feat_rows, a, b, n=S.N_TOP_FEATURES):
    sub = feat_rows[(feat_rows.real == a) & (feat_rows.predit == b)].sort_values("separacio_generes", ascending=False)
    return sub.caracteristica.head(n).tolist()
