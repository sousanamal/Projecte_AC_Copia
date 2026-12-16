"""Avaluació final (W4): una sola ordre des de l'arrel del repositori.

    python W4/test/run_test.py

Fa, en aquest ordre: (1) comprovacions de configuració i de no-fuga, (2) carrega o ajusta (NOMÉS amb train) el vocabulari BoAW
i l'SVM final, (3) prediu validation i test, (4) mètriques, IC i bootstrap, (5) confiança, (6) anàlisi acústica dels errors
amb features_30_sec.csv, (7) gràfics i informe. No optimitza res i no toca el codi de setmanes anteriors.
Reutilitza: W3/BlocA/src (dades, MFCC amb memòria cau, K-Means/BoAW) i make_model de W4/Classificador final/experiment.py."""
import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd

import settings as S

sys.path.insert(0, str(S.BLOC_A))
from src.boaw import fit_dictionary, histograms          # noqa: E402  (pipeline de W3/BlocA)
from src.cleaning import get_valid_files                 # noqa: E402
from src.data import get_data_cfg, make_split, take      # noqa: E402
from src.features import hop_from_overlap                # noqa: E402

import analysis as A                                     # noqa: E402
import plots as P                                        # noqa: E402
import report as R                                       # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(msg):
    print(f"[W4/test] {msg}", flush=True)


def load_final_module():
    """Importa W4/Classificador final/experiment.py per reutilitzar make_model i CONFIG (el nom de la carpeta té un espai)."""
    spec = importlib.util.spec_from_file_location("classificador_final", S.CLASSIFICADOR_FINAL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ comprovacions
def verify_setup(mod, files, y, split, tracks):
    exp = dict(S.FINAL)
    got = {k: mod.CONFIG[k] for k in exp}
    if got != exp:
        raise RuntimeError(f"Discrepància de configuració: enunciat {exp} vs experiment.py {got}")
    raw = json.loads(S.W2_SPLIT.read_text())
    pos = set(files)
    absent = {k: [f for f in v if f not in pos] for k, v in raw.items()}
    if absent["test"]:
        raise RuntimeError(f"Pistes de test absents del dataset net (s'alteraria el test): {absent['test']}")
    tr, va, te = (set(map(int, split[k])) for k in ("train", "val", "test"))
    if tr & va or tr & te or va & te:
        raise RuntimeError("Els conjunts train/val/test no són disjunts")
    if len(te) != len(raw["test"]):
        raise RuntimeError("El test carregat no coincideix amb W2/results/split.json")
    if set(files[i] for i in te) != set(raw["test"]):
        raise RuntimeError("Els noms del test no coincideixen amb split.json")
    hashes = {}
    for name, idx in (("train", tr), ("val", va), ("test", te)):
        for i in idx:
            hashes.setdefault(hashlib.sha1(np.ascontiguousarray(tracks[i]).tobytes()).hexdigest(), set()).add(name)
    dup = sum(1 for s in hashes.values() if len(s) > 1)
    n_cls = len(set(y.tolist()))
    return {"config_enunciat": exp, "n_train": len(tr), "n_val": len(va), "n_test": len(te), "conjunts_disjunts": True,
            "pistes_split_absents": {k: len(v) for k, v in absent.items()}, "duplicats_exactes_entre_conjunts": dup,
            "hop": hop_from_overlap(S.FINAL["n_fft"], S.FINAL["overlap"]), "gamma_svc": S.SVM["gamma_f"] / S.FINAL["k"],
            "n_generes": n_cls, "dim_frame": int(tracks[0].shape[1])}


def verify_model(dictionary, clf):
    scaler, km = dictionary
    svc = clf[-1]
    ok = {"k_means_clusters": km.n_clusters == S.FINAL["k"], "svc_kernel_rbf": svc.kernel == "rbf",
          "svc_C": float(svc.C) == float(S.SVM["C"]), "svc_gamma": bool(np.isclose(svc.gamma, S.SVM["gamma_f"] / S.FINAL["k"])),
          "dim_histograma": int(svc.n_features_in_) == S.FINAL["k"], "dim_mfcc": int(scaler.n_features_in_) == 20}
    if not all(ok.values()):
        raise RuntimeError(f"Els objectes carregats no coincideixen amb la configuració definitiva: {ok}")
    return ok


def fit_or_load(mod, tracks, y, files, tr, refit):
    """Carrega els artefactes si existeixen I les seves metadades coincideixen; si no, els ajusta NOMÉS amb train."""
    train_sha = hashlib.sha256("\n".join(sorted(files[i] for i in tr)).encode()).hexdigest()
    meta = {"config": S.FINAL, "svm": S.SVM, "seed": S.SEED, "n_train": int(len(tr)), "train_sha256": train_sha, "n_mfcc": 20}
    f_meta, f_dict, f_clf = (S.ARTIFACTS / n for n in ("meta.json", "vocabulari_boaw.joblib", "svm_final.joblib"))
    if not refit and f_meta.exists() and f_dict.exists() and f_clf.exists() and json.loads(f_meta.read_text()) == json.loads(json.dumps(meta)):
        log("Carrego els artefactes entrenats amb train (metadades coincidents).")
        return joblib.load(f_dict), joblib.load(f_clf), train_sha
    log(f"Ajusto vocabulari BoAW (k={S.FINAL['k']}) i SVM NOMÉS amb {len(tr)} pistes de train...")
    dictionary = fit_dictionary(take(tracks, tr), S.FINAL["k"], S.SEED)
    Htr = histograms(take(tracks, tr), dictionary)
    clf = mod.make_model("svm", S.SVM, S.FINAL["k"]).fit(Htr, y[tr])
    joblib.dump(dictionary, f_dict)
    joblib.dump(clf, f_clf)
    f_meta.write_text(json.dumps(meta, indent=1))
    return dictionary, clf, train_sha


def predict(clf, dictionary, tracks, idx, files, y, genres):
    H = histograms(take(tracks, idx), dictionary)          # amb el vocabulari de train
    pred = clf.predict(H)
    df = pd.DataFrame({"id_canço": idx, "fitxer": [files[i] for i in idx], "y_real": y[idx], "y_predit": pred})
    df["real"], df["predit"] = genres[df.y_real.to_numpy()], genres[df.y_predit.to_numpy()]
    df["correcte"] = df.y_real == df.y_predit
    return pd.concat([df, A.decision_measures(clf, H)], axis=1)


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refit", action="store_true", help="reajusta el vocabulari i l'SVM encara que hi hagi artefactes")
    ap.add_argument("--features-csv", type=S.Path, default=S.FEATURES_CSV, help="ruta de features_30_sec.csv")
    ap.add_argument("--n-boot", type=int, default=S.N_BOOTSTRAP)
    args = ap.parse_args()
    S.ensure_dirs()

    mod = load_final_module()
    log("Carrego dades i MFCC (memòria cau de W3/BlocA si existeix)...")
    tracks, y, genres_list, _ = get_data_cfg(S.FINAL["feature"], {k: S.FINAL[k] for k in ("n_fft", "overlap", "k")})
    files, y_chk, _ = get_valid_files()
    if len(files) != len(tracks) or not np.array_equal(y, y_chk):
        raise RuntimeError("Les pistes i les etiquetes no estan alineades")
    genres = np.array(genres_list)
    split = make_split(files, y)
    tr, va, te = (np.asarray(split[k]) for k in ("train", "val", "test"))

    checks = verify_setup(mod, files, y, split, tracks)
    dictionary, clf, train_sha = fit_or_load(mod, tracks, y, files, tr, args.refit)
    checks["train_sha256"] = train_sha
    checks["objectes_coincideixen_amb_la_configuracio"] = verify_model(dictionary, clf)
    log(f"Configuració verificada: {checks['config_enunciat']}, SVM {S.SVM}, gamma={checks['gamma_svc']:.2e}")
    log(f"Duplicats exactes entre conjunts: {checks['duplicats_exactes_entre_conjunts']}")

    val_df, test_df = (predict(clf, dictionary, tracks, idx, files, y, genres) for idx in (va, te))
    val_df.to_csv(S.PREDICTIONS / "val_prediccions.csv", index=False)
    test_df.to_csv(S.PREDICTIONS / "test_prediccions.csv", index=False)

    # ---------------- A. mètriques, IC, bootstrap, comparació
    m_test, rep_test = A.compute_metrics(test_df.y_real, test_df.y_predit, genres)
    m_val, rep_val = A.compute_metrics(val_df.y_real, val_df.y_predit, genres)
    test_sum, val_sum = A.accuracy_summary(test_df.y_real, test_df.y_predit), A.accuracy_summary(val_df.y_real, val_df.y_predit)
    boot, boot_acc = A.bootstrap_accuracy(test_df.y_real.to_numpy(), test_df.y_predit.to_numpy(), args.n_boot)
    cv = A.load_cv_reference()
    gen_table, diffs = A.generalization_table(cv, val_sum, test_sum, boot)
    rep_test.to_csv(S.METRICS / "classification_report_test.csv")
    rep_val.to_csv(S.METRICS / "classification_report_validation.csv")
    gen_table.to_csv(S.METRICS / "comparacio_cv_validation_test.csv", index=False)
    np.save(S.METRICS / "bootstrap_accuracy_replicas.npy", boot_acc)
    save_json(S.METRICS / "metriques_test.json", {**m_test, "accuracy_ci": {"bootstrap": boot, "wilson": [test_sum["wilson_low"], test_sum["wilson_high"]],
                                                    "clopper_pearson": [test_sum["clopper_pearson_low"], test_sum["clopper_pearson_high"]]}})
    save_json(S.METRICS / "metriques_validation.json", {**m_val, "accuracy_wilson": [val_sum["wilson_low"], val_sum["wilson_high"]]})
    save_json(S.METRICS / "cv_referencia.json", cv)
    save_json(S.METRICS / "diferencies_cv_val_test.json", diffs)

    # ---------------- B.1 matrius de confusió (mateix ordre de gèneres = ordre alfabètic del projecte)
    cm_v = A.confusion_counts(val_df.y_real, val_df.y_predit, len(genres))
    cm_t = A.confusion_counts(test_df.y_real, test_df.y_predit, len(genres))
    pd.DataFrame(cm_v, index=genres, columns=genres).to_csv(S.METRICS / "matriu_confusio_validation.csv", index_label="real")
    pd.DataFrame(cm_t, index=genres, columns=genres).to_csv(S.METRICS / "matriu_confusio_test.csv", index_label="real")
    conf_compare = A.compare_confusions(cm_v, cm_t, genres)
    conf_compare.to_csv(S.METRICS / "confusions_validation_vs_test.csv", index=False)

    # ---------------- C. confiança
    conf_summary, conf_genre, conf_cov = A.confidence_analysis(test_df, genres)
    conf_genre.to_csv(S.METRICS / "confiança_per_genere.csv", index=False)
    conf_cov.to_csv(S.METRICS / "confiança_cobertura.csv", index=False)
    save_json(S.METRICS / "confiança_resum.json", conf_summary)
    thr = conf_summary["llindar_confiança_alta"]

    # ---------------- B.2 / D. anàlisi acústica (CSV només per descriure)
    feat = A.load_features(args.features_csv)
    cols = A.feature_columns(feat)
    merged, feat_checks = A.match_with_features(test_df, feat, files)
    save_json(S.METRICS / "correspondencia_csv.json", feat_checks)
    pair_summary, pair_features = A.pair_analysis(merged, feat, cols, genres)
    pair_summary.to_csv(S.METRICS / "acustica_parelles_resum.csv", index=False)
    pair_features.to_csv(S.METRICS / "acustica_parelles_caracteristiques.csv", index=False)

    errors = merged[~merged.correcte].copy()
    dist = A.acoustic_distances(feat, cols, errors[["filename", "real", "predit"]])
    errors = pd.concat([errors, dist], axis=1)
    errors["percentil_atipicitat_real"] = [A.genre_self_distance_percentile(feat, cols, f, g) for f, g in zip(errors.filename, errors.real)]
    errors["confiança_alta"] = errors.marge_ovr >= thr
    errors["error"] = 1
    keep = ["id_canço", "fitxer", "filename", "real", "predit", "error", "marge_ovr", "marge_vots", "marge_ovo_min", "confiança_alta",
            "proximitat_al_predit", "dist_real", "dist_predit", "percentil_atipicitat_real"] + S.PRIORITY_FEATURES
    errors = errors.sort_values(["real", "predit", "marge_ovr"], ascending=[True, True, False])[keep].reset_index(drop=True)
    errors.to_csv(S.PREDICTIONS / "errors_test_detall.csv", index=False)

    hi, lo_ = errors[errors.confiança_alta], errors[~errors.confiança_alta]
    if len(errors) >= 4:
        rho = A.stats.spearmanr(errors.marge_ovr, errors.proximitat_al_predit)
        conf_ac = (f"Entre els errors, correlació de Spearman marge–proximitat acústica al gènere predit: ρ = {rho.statistic:.2f} (p = {rho.pvalue:.2f}, n = {len(errors)}). "
                   f"Errors amb marge alt: {int((hi.proximitat_al_predit > 0).sum())}/{len(hi)} més a prop del gènere predit; amb marge baix: {int((lo_.proximitat_al_predit > 0).sum())}/{len(lo_)}. "
                   "n és petita: lectura qualitativa.")
    else:
        conf_ac = "Hi ha massa pocs errors per relacionar confiança i proximitat acústica."

    # ---------------- gràfics
    log("Genero els gràfics...")
    P.plot_performance(cv, val_sum, test_sum, boot)
    P.plot_confusions(A.row_normalize(cm_v), A.row_normalize(cm_t), list(genres), val_sum["accuracy"], test_sum["accuracy"], len(val_df), len(test_df))
    P.plot_confidence(test_df, conf_cov, thr, list(genres))
    rel = pair_summary[pair_summary.relevant].head(S.N_TOP_PAIRS_PLOT)
    for p in rel.itertuples():
        P.plot_pair_features(feat, merged, pair_features, p.real, p.predit, A.top_features_for_pair(pair_features, p.real, p.predit))
    if len(errors) >= 3:
        P.plot_closeness_vs_margin(errors)

    ctx = dict(genres=list(genres), checks=checks, feat_checks=feat_checks, generalization=gen_table.round(4), diffs=diffs, cv=cv, val_sum=val_sum,
               test_sum=test_sum, boot=boot, m_test=m_test, rep_test=rep_test, rep_val=rep_val, conf_compare=conf_compare,
               pair_summary=pair_summary, pair_features=pair_features, conf_summary=conf_summary, conf_genre=conf_genre.round(3),
               conf_cov=conf_cov.round(3), conf_acoustic_text=conf_ac, errors=errors)
    R.write_report(S.RESULTS / "informe_w4.md", ctx)
    save_json(S.METRICS / "verificacions.json", checks)
    save_json(S.METRICS / "execucio.json", {"data": datetime.now().isoformat(timespec="seconds"), "python": platform.python_version(),
                                            "args": {k: str(v) for k, v in vars(args).items()}})
    log(f"Test: accuracy {test_sum['accuracy']:.3f} ({test_sum['correctes']}/{test_sum['n']}), IC bootstrap 95% [{boot['ci_low']:.3f}, {boot['ci_high']:.3f}]")
    log(f"Validation: {val_sum['accuracy']:.3f} | CV: {cv['accuracy_mitjana']:.3f}")
    log(f"Resultats a {S.RESULTS} (informe: informe_w4.md)")


if __name__ == "__main__":
    main()
