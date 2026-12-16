# Avaluació final W4 — generalització i anàlisi d'errors

_Document generat per `W4/test/run_test.py`. Separa resultats observats, explicacions possibles i conclusions._

## 0. Configuració i comprovacions

- Configuració (comprovada al codi i als objectes ajustats): MFCC (20 coeficients), n_fft=1024, solapament 25% (hop=768), k=1000, SVM RBF amb C=100 i gamma_f=0.03 (gamma de SVC = gamma_f/k = 3.00e-05; és la definició de l'escombrat de W4, `gamma = gamma_f / dimensió`).
- Partició: `W2/results/split.json` → train 699, validation 150, test 150 pistes; conjunts disjunts: True; pistes de la partició absents del dataset net: {'train': 0, 'val': 0, 'test': 0}.
- Vocabulari BoAW (K-Means), escalador de frames, escalador d'histogrames i SVM ajustats **només amb 699 pistes de train** (hash de les pistes d'entrenament: `8116d0c0bc58…`). Cap transformació s'ajusta amb validation ni test.
- Duplicats exactes de característiques entre conjunts: 7.
- Correspondència amb `features_30_sec.csv` (per nom de fitxer): 1000 files al CSV, noms únics: True, pistes de test absents: 0, etiquetes que no coincideixen: 0; files del CSV fora del projecte: ['jazz.00054.wav'].

## A. Generalització: CV, validation i test

| conjunt | n | accuracy | ic_low | ic_high | ic_tipus |
|---|---|---|---|---|---|
| CV (5 folds, mitjana) | 849 | 0.722 | 0.676 | 0.753 | mín–màx dels folds |
| Validation (train→val) | 150 | 0.727 | 0.650 | 0.792 | Wilson 95% |
| Test | 150 | 0.700 | 0.627 | 0.773 | bootstrap percentils 95% |

- Test: accuracy **0.700** (105/150 pistes); IC 95% bootstrap [0.627, 0.773], IC de Wilson [0.622, 0.768], IC exacte de Clopper-Pearson [0.620, 0.772].
- Validation (mateixa configuració, entrenada només amb train): 0.727 (150 pistes). CV: mitjana 0.722 (folds 0.676–0.753).
- Diferències: test − validation = -0.027; test − mitjana CV = -0.022. L'error estàndard binomial del test és ≈ 0.037 i el de la diferència validation–test ≈ 0.052 (z orientatiu = -0.51).
- **Lectura:** la mitjana de CV i la validation cauen dins de l'IC del test; amb aquest nombre de pistes la diferència observada no es pot distingir del soroll de mostreig.

**Mètriques del test**

| mètrica | valor |
|---|---|
| n_pistes | 150.000 |
| accuracy | 0.700 |
| precision_macro | 0.721 |
| recall_macro | 0.700 |
| f1_macro | 0.705 |
| precision_weighted | 0.721 |
| recall_weighted | 0.700 |
| f1_weighted | 0.705 |

**Classification report (test)**

| classe | precision | recall | f1-score | support |
|---|---|---|---|---|
| blues | 0.500 | 0.533 | 0.516 | 15.000 |
| classical | 1.000 | 0.933 | 0.966 | 15.000 |
| country | 0.706 | 0.800 | 0.750 | 15.000 |
| disco | 0.533 | 0.533 | 0.533 | 15.000 |
| hiphop | 0.786 | 0.733 | 0.759 | 15.000 |
| jazz | 0.846 | 0.733 | 0.786 | 15.000 |
| metal | 1.000 | 0.667 | 0.800 | 15.000 |
| pop | 0.800 | 0.800 | 0.800 | 15.000 |
| reggae | 0.600 | 0.800 | 0.686 | 15.000 |
| rock | 0.438 | 0.467 | 0.452 | 15.000 |
| accuracy | 0.700 | 0.700 | 0.700 | 0.700 |
| macro avg | 0.721 | 0.700 | 0.705 | 150.000 |
| weighted avg | 0.721 | 0.700 | 0.705 | 150.000 |

**Bootstrap** (10000 rèpliques de les parelles (real, predit), sense reentrenar): mitjana 0.700, desviació 0.037, IC 95% [0.627, 0.773].

*Què representa l'interval:* la variabilitat de l'accuracy deguda a **quines 150 pistes** formen el test, suposant que són una mostra independent de la població de pistes. *Limitacions:* (1) no inclou la variabilitat de l'entrenament (un sol model, una sola llavor); (2) GTZAN té pistes repetides i de mateix artista, de manera que les pistes no són del tot independents i l'interval és, si de cas, massa estret; (3) amb 150 pistes l'amplada és d'uns ±7 punts: la incertesa és considerable; (4) CV, validation i test no mesuren les mateixes dades ni tenen la mateixa variància (≈170, 150 i 150 pistes; la CV usa 5 models diferents i les mateixes pistes que la validation), així que les diferències no són un test d'hipòtesi estricte.

## B.1. Matrius de confusió (validation vs test)

Figura: `figures/02_matrius_confusio_val_test.png`.

- Millors gèneres al test (recall): classical (0.93), country (0.80), reggae (0.80). Pitjors: rock (0.47), blues (0.53), disco (0.53).
- A validation: millors classical (1.00), pop (0.93), metal (0.80); pitjors country (0.60), jazz (0.60), rock (0.60).
- Correlació de Spearman del recall per gènere validation–test: ρ = 0.23 (p = 0.528); amb 10 gèneres i ~15 pistes per gènere és orientativa.

**Confusions al test i la seva presència a validation (casos absoluts)**

| real | predit | casos_val | fraccio_de_la_classe_real_val | casos_test | fraccio_de_la_classe_real_test | estat |
|---|---|---|---|---|---|---|
| rock | blues | 0 | 0.000 | 3 | 0.200 | només test |
| country | rock | 3 | 0.200 | 2 | 0.133 | als dos |
| jazz | country | 3 | 0.200 | 2 | 0.133 | als dos |
| disco | pop | 2 | 0.133 | 2 | 0.133 | als dos |
| metal | blues | 2 | 0.133 | 2 | 0.133 | als dos |
| blues | rock | 1 | 0.067 | 2 | 0.133 | als dos |
| jazz | blues | 1 | 0.067 | 2 | 0.133 | als dos |
| pop | reggae | 1 | 0.067 | 2 | 0.133 | als dos |
| rock | disco | 1 | 0.067 | 2 | 0.133 | als dos |
| blues | country | 0 | 0.000 | 2 | 0.133 | només test |
| blues | disco | 0 | 0.000 | 2 | 0.133 | només test |
| disco | hiphop | 0 | 0.000 | 2 | 0.133 | només test |
| disco | reggae | 0 | 0.000 | 2 | 0.133 | només test |
| metal | rock | 0 | 0.000 | 2 | 0.133 | només test |
| hiphop | reggae | 4 | 0.267 | 1 | 0.067 | als dos |

- Confusions als dos conjunts: 16; només al test: 14; només a validation: 12. Amb 1–3 casos per cel·la, les aparicions/desaparicions poden ser soroll.

## B.2. Anàlisi acústica dels errors (només descriptiva)

Les característiques del CSV **no** han entrat al model: només descriuen les prediccions ja fetes. «Referència» = totes les pistes del gènere al CSV (sense les pròpies pistes mal classificades de la parella); inclou pistes de train/val/test.

| real | predit | n_errors | relevant | n_encerts_mateix_genere_test | frac_errors_mes_aprop_del_predit | frac_encerts_test_mes_aprop_del_predit | frac_ref_real_mes_aprop_del_predit | percentil_atipicitat_mediana_errors |
|---|---|---|---|---|---|---|---|---|
| rock | blues | 3 | True | 7 | 0.667 | 0.143 | 0.268 | 65.000 |
| blues | country | 2 | False | 8 | 0.000 | 0.500 | 0.347 | 12.000 |
| blues | rock | 2 | False | 8 | 0.000 | 0.125 | 0.398 | 19.000 |
| disco | pop | 2 | False | 8 | 1.000 | 0.250 | 0.265 | 60.500 |
| disco | hiphop | 2 | False | 8 | 0.500 | 0.125 | 0.265 | 85.500 |
| blues | disco | 2 | False | 8 | 0.500 | 0.125 | 0.255 | 21.500 |
| disco | reggae | 2 | False | 8 | 0.500 | 0.000 | 0.173 | 80.000 |
| rock | disco | 2 | False | 7 | 1.000 | 0.143 | 0.378 | 81.500 |
| metal | rock | 2 | False | 10 | 0.000 | 0.300 | 0.163 | 61.000 |
| pop | reggae | 2 | False | 12 | 0.500 | 0.000 | 0.122 | 70.000 |
| jazz | country | 2 | False | 11 | 0.000 | 0.182 | 0.112 | 29.500 |
| metal | blues | 2 | False | 10 | 0.000 | 0.200 | 0.092 | 75.000 |
| jazz | blues | 2 | False | 11 | 0.000 | 0.091 | 0.133 | 23.500 |
| country | rock | 2 | False | 12 | 0.000 | 0.167 | 0.245 | 37.500 |
| hiphop | reggae | 1 | False | 11 | 1.000 | 0.182 | 0.222 | 79.000 |
| hiphop | pop | 1 | False | 11 | 0.000 | 0.182 | 0.263 | 1.000 |
| hiphop | disco | 1 | False | 11 | 0.000 | 0.273 | 0.263 | 78.000 |
| disco | rock | 1 | False | 8 | 1.000 | 0.375 | 0.263 | 34.000 |
| classical | jazz | 1 | False | 14 | 1.000 | 0.000 | 0.101 | 77.000 |
| blues | reggae | 1 | False | 8 | 1.000 | 0.375 | 0.253 | 41.000 |
| country | blues | 1 | False | 12 | 0.000 | 0.250 | 0.303 | 74.000 |
| hiphop | rock | 1 | False | 11 | 1.000 | 0.273 | 0.232 | 52.000 |
| pop | disco | 1 | False | 12 | 0.000 | 0.083 | 0.081 | 97.000 |
| metal | reggae | 1 | False | 10 | 0.000 | 0.100 | 0.030 | 98.000 |
| reggae | hiphop | 1 | False | 12 | 1.000 | 0.167 | 0.232 | 87.000 |
| reggae | disco | 1 | False | 12 | 0.000 | 0.000 | 0.111 | 81.000 |
| reggae | rock | 1 | False | 12 | 1.000 | 0.000 | 0.081 | 36.000 |
| rock | country | 1 | False | 7 | 1.000 | 0.000 | 0.404 | 97.000 |
| rock | jazz | 1 | False | 7 | 1.000 | 0.000 | 0.182 | 67.000 |
| rock | reggae | 1 | False | 7 | 1.000 | 0.000 | 0.212 | 51.000 |

Les fraccions comparen la distància euclidiana (57 característiques estandarditzades, centroide = mediana del gènere sense la pròpia pista) al gènere real i al predit. Els encerts del mateix gènere i la referència serveixen de **control**: si també queden sovint més a prop del gènere predit, la proximitat dels errors no és especial.

### rock → blues (3 errors)

| caracteristica | separacio_generes | mediana_ref_real | mediana_errors | mediana_ref_predit | posicio_relativa_errors | frac_errors_del_costat_del_predit |
|---|---|---|---|---|---|---|
| spectral_centroid_mean | 0.538 | 2294.786 | 1711.040 | 1630.675 | 0.879 | 0.667 |
| chroma_stft_var | 0.527 | 0.085 | 0.082 | 0.091 | -0.399 | 0.333 |
| mfcc13_var | 0.513 | 46.255 | 49.384 | 64.975 | 0.167 | 0.333 |
| mfcc16_var | 0.501 | 40.942 | 45.141 | 58.252 | 0.243 | 0.333 |
| mfcc12_var | 0.498 | 46.562 | 47.460 | 67.387 | 0.043 | 0.333 |
| spectral_bandwidth_mean | 0.489 | 2211.314 | 2106.541 | 1973.592 | 0.441 | 0.333 |

- En 1 de les 6 característiques que millor separen rock de blues, la mediana dels errors queda més a prop de la de blues (posició relativa > 0.5; 0 = mediana del real, 1 = mediana del predit).
- Figura: `figures/04_acustica_rock_a_blues.png`.

Confusions amb menys de 3 casos (29 parelles, 42 errors): no hi ha prou dades per extreure conclusions; són a `metrics/acustica_parelles_resum.csv`.

## C. Confiança de les prediccions

L'SVC és un-contra-un: `decision_function` (ovr) = vots OvO + un terme de desempat (−1/3, 1/3). El **marge OvR** (1r − 2n) és una confiança **relativa**, no una probabilitat (l'SVM del model final no està calibrat i no s'ha activat `probability=True`).

- Marge mitjà: encerts 1.08, errors 0.97; mediana encerts 1.02, errors 1.01.
- AUC (probabilitat que un encert tingui més marge que un error): 0.65 (0.5 = el marge no distingeix).
- Errors amb marge ≥ mediana dels encerts (1.02): 13 de 45.

**Accuracy si només es retenen les prediccions més segures**

| cobertura | n | accuracy |
|---|---|---|
| 1.000 | 150.000 | 0.700 |
| 0.900 | 135.000 | 0.756 |
| 0.800 | 120.000 | 0.758 |
| 0.700 | 105.000 | 0.781 |
| 0.600 | 90.000 | 0.822 |
| 0.500 | 75.000 | 0.800 |
| 0.400 | 60.000 | 0.800 |
| 0.300 | 45.000 | 0.756 |

**Per gènere real**

| real | n | accuracy | marge_mitja | marge_mediana | marge_mitja_errors |
|---|---|---|---|---|---|
| blues | 15 | 0.533 | 0.888 | 1.010 | 0.727 |
| classical | 15 | 0.933 | 1.018 | 1.013 | 1.013 |
| country | 15 | 0.800 | 1.091 | 1.019 | 0.675 |
| disco | 15 | 0.533 | 0.948 | 1.009 | 1.008 |
| hiphop | 15 | 0.733 | 1.016 | 1.013 | 1.018 |
| jazz | 15 | 0.733 | 1.235 | 1.051 | 1.251 |
| metal | 15 | 0.667 | 1.169 | 1.052 | 1.237 |
| pop | 15 | 0.800 | 1.095 | 1.024 | 1.359 |
| reggae | 15 | 0.800 | 1.025 | 1.031 | 0.687 |
| rock | 15 | 0.467 | 1.011 | 1.019 | 0.881 |

Figura: `figures/03_confianca_prediccions.png`. Entre els errors, correlació de Spearman marge–proximitat acústica al gènere predit: ρ = -0.02 (p = 0.90, n = 45). Errors amb marge alt: 7/13 més a prop del gènere predit; amb marge baix: 13/32. n és petita: lectura qualitativa.

## D. Errors del test

Total: 45 errors de 150 pistes (`predictions/errors_test_detall.csv`).

| fitxer | real | predit | marge_ovr | marge_vots | proximitat_al_predit | percentil_atipicitat_real |
|---|---|---|---|---|---|---|
| blues/blues.00087.wav | blues | country | 1.008 | 1.000 | -0.089 | 22.000 |
| blues/blues.00002.wav | blues | country | 0.002 | 0.000 | -0.568 | 2.000 |
| blues/blues.00074.wav | blues | disco | 0.008 | 0.000 | 0.954 | 18.000 |
| blues/blues.00082.wav | blues | disco | 0.006 | 0.000 | -0.209 | 25.000 |
| blues/blues.00052.wav | blues | reggae | 1.002 | 1.000 | 0.893 | 41.000 |
| blues/blues.00095.wav | blues | rock | 2.053 | 2.000 | -1.604 | 14.000 |
| blues/blues.00001.wav | blues | rock | 1.010 | 1.000 | -1.501 | 24.000 |
| classical/classical.00099.wav | classical | jazz | 1.013 | 1.000 | 0.471 | 77.000 |
| country/country.00023.wav | country | blues | 0.006 | 0.000 | -0.701 | 74.000 |
| country/country.00054.wav | country | rock | 1.014 | 1.000 | -0.348 | 37.000 |
| country/country.00043.wav | country | rock | 1.003 | 1.000 | -0.019 | 38.000 |
| disco/disco.00063.wav | disco | hiphop | 1.008 | 1.000 | 0.327 | 90.000 |
| disco/disco.00085.wav | disco | hiphop | 0.999 | 1.000 | -0.009 | 81.000 |
| disco/disco.00026.wav | disco | pop | 1.046 | 1.000 | 1.556 | 39.000 |
| disco/disco.00029.wav | disco | pop | 1.009 | 1.000 | 1.946 | 82.000 |
| disco/disco.00027.wav | disco | reggae | 1.002 | 1.000 | 2.132 | 95.000 |
| disco/disco.00021.wav | disco | reggae | 0.983 | 1.000 | -0.439 | 65.000 |
| disco/disco.00020.wav | disco | rock | 1.010 | 1.000 | 0.121 | 34.000 |
| hiphop/hiphop.00018.wav | hiphop | disco | 1.013 | 1.000 | -1.255 | 78.000 |
| hiphop/hiphop.00029.wav | hiphop | pop | 1.010 | 1.000 | -0.101 | 1.000 |
| hiphop/hiphop.00099.wav | hiphop | reggae | 1.042 | 1.000 | 0.025 | 79.000 |
| hiphop/hiphop.00015.wav | hiphop | rock | 1.007 | 1.000 | 2.126 | 52.000 |
| jazz/jazz.00020.wav | jazz | blues | 1.007 | 1.000 | -1.877 | 9.000 |
| jazz/jazz.00009.wav | jazz | blues | 1.000 | 1.000 | -0.898 | 38.000 |
| jazz/jazz.00033.wav | jazz | country | 2.001 | 2.000 | -1.066 | 25.000 |
| jazz/jazz.00090.wav | jazz | country | 0.994 | 1.000 | -1.444 | 34.000 |
| metal/metal.00030.wav | metal | blues | 2.018 | 2.000 | -0.317 | 88.000 |
| metal/metal.00090.wav | metal | blues | 1.062 | 1.000 | -1.267 | 62.000 |
| metal/metal.00089.wav | metal | reggae | 1.069 | 1.000 | -0.647 | 98.000 |
| metal/metal.00018.wav | metal | rock | 1.020 | 1.000 | -0.658 | 87.000 |
| metal/metal.00060.wav | metal | rock | 1.013 | 1.000 | -1.973 | 35.000 |
| pop/pop.00064.wav | pop | disco | 1.059 | 1.000 | -2.554 | 97.000 |
| pop/pop.00010.wav | pop | reggae | 2.024 | 2.000 | 0.760 | 66.000 |
| pop/pop.00032.wav | pop | reggae | 0.992 | 1.000 | -2.589 | 74.000 |
| reggae/reggae.00079.wav | reggae | disco | 0.003 | 0.000 | -0.090 | 81.000 |
| reggae/reggae.00022.wav | reggae | hiphop | 1.035 | 1.000 | 0.726 | 87.000 |
| reggae/reggae.00094.wav | reggae | rock | 1.023 | 1.000 | 0.954 | 36.000 |
| rock/rock.00005.wav | rock | blues | 2.020 | 2.000 | 0.194 | 65.000 |
| rock/rock.00063.wav | rock | blues | 0.961 | 1.000 | 0.987 | 99.000 |
| rock/rock.00095.wav | rock | blues | 0.004 | 0.000 | -0.889 | 11.000 |
| rock/rock.00052.wav | rock | country | 2.012 | 2.000 | 1.502 | 97.000 |
| rock/rock.00058.wav | rock | disco | 1.020 | 1.000 | 0.612 | 86.000 |
| rock/rock.00051.wav | rock | disco | 0.009 | 0.000 | 0.934 | 77.000 |
| rock/rock.00055.wav | rock | jazz | 0.019 | 0.000 | 0.025 | 67.000 |
| rock/rock.00003.wav | rock | reggae | 1.004 | 1.000 | 0.519 | 51.000 |

## Conclusions

1. **Generalitza?** Amb accuracy 0.700 (IC 95% [0.627, 0.773]) sobre 150 pistes no vistes, el model manté un rendiment del de CV (Δ = -0.022). Observat: la xifra. No demostrat: que això sigui una garantia de generalització a música fora de GTZAN.
2. **Diferència CV/validation/test:** Δ test−val = -0.027, Δ test−CV = -0.022. Una part de la caiguda esperada és optimisme de selecció: finestra i k es van triar sobre la validation, i C/gamma amb CV sobre train+validation. Si la diferència queda dins de l'IC, no hi ha evidència d'un problema de generalització; si no, no es pot atribuir amb aquestes dades a una causa concreta.
3. **Gèneres fàcils/difícils:** Millors gèneres al test (recall): classical (0.93), country (0.80), reggae (0.80). Pitjors: rock (0.47), blues (0.53), disco (0.53). (amb ~15 pistes per gènere: evidència qualitativa).
4. **Confusions sistemàtiques (presents a validation i test, ≥ 2 casos a cada un):** country→rock (3 val / 2 test), jazz→country (3 val / 2 test), disco→pop (2 val / 2 test), metal→blues (2 val / 2 test).
5. **Les característiques acústiques ajuden a explicar-les?** rock→blues: 67% dels errors més a prop del predit (control: 14% dels encerts del test, 27% de la referència). Això és una associació descriptiva, no causalitat: el CSV no és el que veu el model (histogrames BoAW de MFCC per frames).
6. **Característiques compartides amb el gènere predit:** vegeu les taules per parella (posició relativa > 0.5) i les figures `04_acustica_*`; només tenen valor interpretatiu per a les parelles relevants i amb n petit.
7. **Confiança coherent amb encerts/errors?** AUC = 0.65: el marge és informatiu. Errors amb marge alt: 13 de 45.
8. **Limitacions:** (a) 150 pistes de test: IC d'uns ±7 punts i ~15 pistes per gènere; (b) GTZAN té duplicats/artistes repetits i no té metadades d'artista, de manera que el test pot ser més fàcil que música realment nova; (c) la validation s'ha reutilitzat per triar configuració, no és un holdout net; (d) un sol model i una sola llavor; (e) els marges de l'SVM no són probabilitats calibrades; (f) les característiques del CSV són globals de 30 s, no les del model; (g) cap error individual s'atribueix a una característica concreta.

