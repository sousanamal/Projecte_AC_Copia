"""Genera results/informe_w4.md: resultats observats + interpretació prudent (apta per a la memòria).
Els números surten dels resultats; les frases condicionals només descriuen el que s'ha observat."""
import numpy as np
import pandas as pd
from scipy import stats

import settings as S


def md_table(df, floatfmt="{:.3f}"):
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(floatfmt.format(v) if isinstance(v, (float, np.floating)) and not pd.isna(v) else ("" if pd.isna(v) else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def _generalization_text(c):
    t, v, cv, b, d = c["test_sum"], c["val_sum"], c["cv"], c["boot"], c["diffs"]
    lo, hi = b["ci_low"], b["ci_high"]
    s = [f"- Test: accuracy **{t['accuracy']:.3f}** ({t['correctes']}/{t['n']} pistes); IC 95% bootstrap [{lo:.3f}, {hi:.3f}], "
         f"IC de Wilson [{t['wilson_low']:.3f}, {t['wilson_high']:.3f}], IC exacte de Clopper-Pearson [{t['clopper_pearson_low']:.3f}, {t['clopper_pearson_high']:.3f}].",
         f"- Validation (mateixa configuració, entrenada només amb train): {v['accuracy']:.3f} ({v['n']} pistes). CV: mitjana {cv['accuracy_mitjana']:.3f} "
         f"(folds {cv['min_fold']:.3f}–{cv['max_fold']:.3f}).",
         f"- Diferències: test − validation = {d['test_menys_validation']:+.3f}; test − mitjana CV = {d['test_menys_cv_mitjana']:+.3f}. "
         f"L'error estàndard binomial del test és ≈ {t['error_estandard_binomial']:.3f} i el de la diferència validation–test ≈ {d['error_estandard_dif_val_test']:.3f} "
         f"(z orientatiu = {d['z_orientatiu_val_test']:+.2f})."]
    inside_cv, inside_val = lo <= cv["accuracy_mitjana"] <= hi, lo <= v["accuracy"] <= hi
    if inside_cv and inside_val:
        s.append("- **Lectura:** la mitjana de CV i la validation cauen dins de l'IC del test; amb aquest nombre de pistes la diferència observada "
                 "no es pot distingir del soroll de mostreig.")
    elif hi < cv["accuracy_mitjana"]:
        s.append("- **Lectura:** la mitjana de CV queda per sobre de l'IC del test: la caiguda és més gran del que explicaria només el soroll de mostreig "
                 "del test. Pot reflectir optimisme de la selecció (vegeu limitacions) i/o dificultat diferent de les pistes de test, i no es pot separar amb aquestes dades.")
    elif lo > cv["accuracy_mitjana"]:
        s.append("- **Lectura:** el test queda per sobre de la mitjana de CV (fora de l'IC): no indica problemes de generalització, "
                 "però un resultat favorable amb 150 pistes tampoc és una garantia.")
    else:
        s.append("- **Lectura:** el resultat és compatible amb la CV, però la validation queda fora de l'IC del test; la diferència validation–test és "
                 "dins del que permet l'error de mostreig si |z| < 2.")
    return "\n".join(s)


def _confusion_text(c):
    rt, rv = c["rep_test"], c["rep_val"]
    gen = c["genres"]
    rec_t = rt.loc[list(gen), "recall"].astype(float)
    rec_v = rv.loc[list(gen), "recall"].astype(float)
    rho = stats.spearmanr(rec_t, rec_v)
    lines = [f"- Millors gèneres al test (recall): {', '.join(f'{g} ({rec_t[g]:.2f})' for g in rec_t.sort_values(ascending=False).index[:3])}. "
             f"Pitjors: {', '.join(f'{g} ({rec_t[g]:.2f})' for g in rec_t.sort_values().index[:3])}.",
             f"- A validation: millors {', '.join(f'{g} ({rec_v[g]:.2f})' for g in rec_v.sort_values(ascending=False).index[:3])}; "
             f"pitjors {', '.join(f'{g} ({rec_v[g]:.2f})' for g in rec_v.sort_values().index[:3])}.",
             f"- Correlació de Spearman del recall per gènere validation–test: ρ = {rho.statistic:.2f} (p = {rho.pvalue:.3f}); amb 10 gèneres i ~15 pistes per gènere és orientativa."]
    return "\n".join(lines)


def write_report(path, c):
    gen, t, v = c["genres"], c["test_sum"], c["val_sum"]
    pairs, feat_rows = c["pair_summary"], c["pair_features"]
    cmp = c["conf_compare"]
    L = ["# Avaluació final W4 — generalització i anàlisi d'errors", "",
         "_Document generat per `W4/test/run_test.py`. Separa resultats observats, explicacions possibles i conclusions._", ""]

    L += ["## 0. Configuració i comprovacions", "",
          f"- Configuració (comprovada al codi i als objectes ajustats): MFCC (20 coeficients), n_fft={S.FINAL['n_fft']}, solapament {S.FINAL['overlap']:.0%} "
          f"(hop={c['checks']['hop']}), k={S.FINAL['k']}, SVM RBF amb C={S.SVM['C']} i gamma_f={S.SVM['gamma_f']} "
          f"(gamma de SVC = gamma_f/k = {c['checks']['gamma_svc']:.2e}; és la definició de l'escombrat de W4, `gamma = gamma_f / dimensió`).",
          f"- Partició: `W2/results/split.json` → train {c['checks']['n_train']}, validation {c['checks']['n_val']}, test {c['checks']['n_test']} pistes; "
          f"conjunts disjunts: {c['checks']['conjunts_disjunts']}; pistes de la partició absents del dataset net: {c['checks']['pistes_split_absents']}.",
          f"- Vocabulari BoAW (K-Means), escalador de frames, escalador d'histogrames i SVM ajustats **només amb {c['checks']['n_train']} pistes de train** "
          f"(hash de les pistes d'entrenament: `{c['checks']['train_sha256'][:12]}…`). Cap transformació s'ajusta amb validation ni test.",
          f"- Duplicats exactes de característiques entre conjunts: {c['checks']['duplicats_exactes_entre_conjunts']}.",
          f"- Correspondència amb `features_30_sec.csv` (per nom de fitxer): {c['feat_checks']['files_csv']} files al CSV, noms únics: {c['feat_checks']['nom_csv_unic']}, "
          f"pistes de test absents: {c['feat_checks']['pistes_test_absents_al_csv']}, etiquetes que no coincideixen: {c['feat_checks']['etiqueta_csv_diferent_del_genere_real']}; "
          f"files del CSV fora del projecte: {c['feat_checks']['pistes_del_csv_fora_del_projecte']}.", ""]

    L += ["## A. Generalització: CV, validation i test", "", md_table(c["generalization"]), "", _generalization_text(c), "",
          "**Mètriques del test**", "",
          md_table(pd.DataFrame([c["m_test"]]).T.reset_index().rename(columns={"index": "mètrica", 0: "valor"})), "",
          "**Classification report (test)**", "", md_table(c["rep_test"].reset_index().rename(columns={"index": "classe"})), "",
          f"**Bootstrap** ({c['boot']['n_boot']} rèpliques de les parelles (real, predit), sense reentrenar): mitjana {c['boot']['mean']:.3f}, "
          f"desviació {c['boot']['std']:.3f}, IC 95% [{c['boot']['ci_low']:.3f}, {c['boot']['ci_high']:.3f}].", "",
          "*Què representa l'interval:* la variabilitat de l'accuracy deguda a **quines 150 pistes** formen el test, suposant que són una mostra "
          "independent de la població de pistes. *Limitacions:* (1) no inclou la variabilitat de l'entrenament (un sol model, una sola llavor); "
          "(2) GTZAN té pistes repetides i de mateix artista, de manera que les pistes no són del tot independents i l'interval és, si de cas, massa estret; "
          "(3) amb 150 pistes l'amplada és d'uns ±7 punts: la incertesa és considerable; (4) CV, validation i test no mesuren les mateixes dades ni "
          "tenen la mateixa variància (≈170, 150 i 150 pistes; la CV usa 5 models diferents i les mateixes pistes que la validation), així que les diferències "
          "no són un test d'hipòtesi estricte.", ""]

    L += ["## B.1. Matrius de confusió (validation vs test)", "", "Figura: `figures/02_matrius_confusio_val_test.png`.", "", _confusion_text(c), "",
          "**Confusions al test i la seva presència a validation (casos absoluts)**", "",
          md_table(cmp.head(15)), "",
          f"- Confusions als dos conjunts: {int((cmp.estat == 'als dos').sum())}; només al test: {int((cmp.estat == 'només test').sum())}; "
          f"només a validation: {int((cmp.estat == 'només validation').sum())}. Amb 1–3 casos per cel·la, les aparicions/desaparicions poden ser soroll.", ""]

    L += ["## B.2. Anàlisi acústica dels errors (només descriptiva)", "",
          "Les característiques del CSV **no** han entrat al model: només descriuen les prediccions ja fetes. "
          "«Referència» = totes les pistes del gènere al CSV (sense les pròpies pistes mal classificades de la parella); inclou pistes de train/val/test.", "",
          md_table(pairs[["real", "predit", "n_errors", "relevant", "n_encerts_mateix_genere_test", "frac_errors_mes_aprop_del_predit",
                          "frac_encerts_test_mes_aprop_del_predit", "frac_ref_real_mes_aprop_del_predit", "percentil_atipicitat_mediana_errors"]]), "",
          "Les fraccions comparen la distància euclidiana (57 característiques estandarditzades, centroide = mediana del gènere sense la pròpia pista) "
          "al gènere real i al predit. Els encerts del mateix gènere i la referència serveixen de **control**: si també queden sovint més a prop del gènere "
          "predit, la proximitat dels errors no és especial.", ""]
    for p in pairs[pairs.relevant].itertuples():
        top = feat_rows[(feat_rows.real == p.real) & (feat_rows.predit == p.predit)].head(S.N_TOP_FEATURES)
        n_b = int((top.posicio_relativa_errors > 0.5).sum())
        L += [f"### {p.real} → {p.predit} ({p.n_errors} errors)", "",
              md_table(top[["caracteristica", "separacio_generes", "mediana_ref_real", "mediana_errors", "mediana_ref_predit", "posicio_relativa_errors",
                            "frac_errors_del_costat_del_predit"]]), "",
              f"- En {n_b} de les {len(top)} característiques que millor separen {p.real} de {p.predit}, la mediana dels errors queda més a prop de la de {p.predit} "
              "(posició relativa > 0.5; 0 = mediana del real, 1 = mediana del predit).",
              f"- Figura: `figures/04_acustica_{p.real}_a_{p.predit}.png`.", ""]
    low = pairs[~pairs.relevant]
    if len(low):
        L += [f"Confusions amb menys de {S.MIN_CONFUSION_CASES} casos ({len(low)} parelles, {int(low.n_errors.sum())} errors): no hi ha prou dades per extreure conclusions; "
              "són a `metrics/acustica_parelles_resum.csv`.", ""]

    cs, cg, ccov = c["conf_summary"], c["conf_genre"], c["conf_cov"]
    L += ["## C. Confiança de les prediccions", "",
          "L'SVC és un-contra-un: `decision_function` (ovr) = vots OvO + un terme de desempat (−1/3, 1/3). El **marge OvR** (1r − 2n) és una confiança "
          "**relativa**, no una probabilitat (l'SVM del model final no està calibrat i no s'ha activat `probability=True`).", "",
          f"- Marge mitjà: encerts {cs['marge_mitja_encerts']:.2f}, errors {cs['marge_mitja_errors'] if cs['marge_mitja_errors'] is None else round(cs['marge_mitja_errors'], 2)}; "
          f"mediana encerts {cs['marge_mediana_encerts']:.2f}, errors {cs['marge_mediana_errors'] if cs['marge_mediana_errors'] is None else round(cs['marge_mediana_errors'], 2)}.",
          f"- AUC (probabilitat que un encert tingui més marge que un error): {cs['auc_encert_vs_error']:.2f} (0.5 = el marge no distingeix).",
          f"- Errors amb marge ≥ mediana dels encerts ({cs['llindar_confiança_alta']:.2f}): {cs['errors_amb_confiança_alta']} de {cs['errors_totals']}.", "",
          "**Accuracy si només es retenen les prediccions més segures**", "", md_table(ccov), "",
          "**Per gènere real**", "", md_table(cg), "", f"Figura: `figures/03_confianca_prediccions.png`. {c['conf_acoustic_text']}", ""]

    L += ["## D. Errors del test", "", f"Total: {len(c['errors'])} errors de {t['n']} pistes (`predictions/errors_test_detall.csv`).", "",
          md_table(c["errors"][["fitxer", "real", "predit", "marge_ovr", "marge_vots", "proximitat_al_predit", "percentil_atipicitat_real"]]), ""]

    # ---- Conclusions ----
    b, cv, d = c["boot"], c["cv"], c["diffs"]
    auc = cs["auc_encert_vs_error"]
    auc_txt = ("el marge és informatiu" if auc >= 0.65 else "el marge distingeix només feblement" if auc >= 0.55 else "el marge no distingeix encerts d'errors")
    both = cmp[(cmp.estat == "als dos") & (cmp.casos_test >= 2) & (cmp.casos_val >= 2)]
    sys_txt = ", ".join(f"{r.real}→{r.predit} ({r.casos_val} val / {r.casos_test} test)" for r in both.itertuples()) or "cap amb ≥ 2 casos als dos conjunts"
    rel = pairs[pairs.relevant]
    if len(rel):
        ac_txt = "; ".join(f"{p.real}→{p.predit}: {p.frac_errors_mes_aprop_del_predit:.0%} dels errors més a prop del predit "
                           f"(control: {p.frac_encerts_test_mes_aprop_del_predit:.0%} dels encerts del test, {p.frac_ref_real_mes_aprop_del_predit:.0%} de la referència)"
                           for p in rel.itertuples())
    else:
        ac_txt = "cap confusió arriba al mínim de casos; no hi ha prou dades per a una conclusió per parella"
    L += ["## Conclusions", "",
          f"1. **Generalitza?** Amb accuracy {t['accuracy']:.3f} (IC 95% [{b['ci_low']:.3f}, {b['ci_high']:.3f}]) sobre {t['n']} pistes no vistes, el model "
          f"{'manté un rendiment' if abs(d['test_menys_cv_mitjana']) < 0.06 else 'té un rendiment diferent'} del de CV (Δ = {d['test_menys_cv_mitjana']:+.3f}). "
          "Observat: la xifra. No demostrat: que això sigui una garantia de generalització a música fora de GTZAN.",
          f"2. **Diferència CV/validation/test:** Δ test−val = {d['test_menys_validation']:+.3f}, Δ test−CV = {d['test_menys_cv_mitjana']:+.3f}. "
          "Una part de la caiguda esperada és optimisme de selecció: finestra i k es van triar sobre la validation, i C/gamma amb CV sobre train+validation. "
          "Si la diferència queda dins de l'IC, no hi ha evidència d'un problema de generalització; si no, no es pot atribuir amb aquestes dades a una causa concreta.",
          f"3. **Gèneres fàcils/difícils:** {_confusion_text(c).splitlines()[0][2:]} (amb ~15 pistes per gènere: evidència qualitativa).",
          f"4. **Confusions sistemàtiques (presents a validation i test, ≥ 2 casos a cada un):** {sys_txt}.",
          f"5. **Les característiques acústiques ajuden a explicar-les?** {ac_txt}. Això és una associació descriptiva, no causalitat: el CSV no és "
          "el que veu el model (histogrames BoAW de MFCC per frames).",
          "6. **Característiques compartides amb el gènere predit:** vegeu les taules per parella (posició relativa > 0.5) i les figures `04_acustica_*`; "
          "només tenen valor interpretatiu per a les parelles relevants i amb n petit.",
          f"7. **Confiança coherent amb encerts/errors?** AUC = {auc:.2f}: {auc_txt}. Errors amb marge alt: {cs['errors_amb_confiança_alta']} de {cs['errors_totals']}.",
          "8. **Limitacions:** (a) 150 pistes de test: IC d'uns ±7 punts i ~15 pistes per gènere; (b) GTZAN té duplicats/artistes repetits i no té metadades d'artista, "
          "de manera que el test pot ser més fàcil que música realment nova; (c) la validation s'ha reutilitzat per triar configuració, no és un holdout net; "
          "(d) un sol model i una sola llavor; (e) els marges de l'SVM no són probabilitats calibrades; (f) les característiques del CSV són globals de 30 s, "
          "no les del model; (g) cap error individual s'atribueix a una característica concreta.", ""]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
