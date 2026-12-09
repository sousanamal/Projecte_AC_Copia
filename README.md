### Classificació de gènere musical amb Bag of Audio Words (GTZAN)

Projecte de grup · *Aprenentatge Computacional* · Universitat Autònoma de Barcelona · curs 2026-27  
**Equip:** Amal, Júlia i Mar · **Projecte 9:** *What should I listen to next?*

#### Objectiu

Classificar el gènere d'una cançó (10 gèneres) a partir del so, **sense deep learning**, i fer-ho amb un mètode que es pugui explicar i justificar: cada cançó es converteix en un histograma de «paraules acústiques» (Bag of Audio Words, BoAW) i un classificador clàssic en prediu el gènere. Les setmanes següents s'hi afegiran l'agrupament (clustering) i un recomanador de cançons similars.

El que es valora no és el valor d'accuracy sinó **cada decisió de disseny i l'evidència que la sustenta** (vegeu el *decision log* més avall).

#### Estructura del repositori

```text
.
├── README.md                    <- aquest document (informe + decision log)
├── requirements.txt
├── descarregar_dades/
│   ├── download_data.py         <- àudio GTZAN (Kaggle)  -> data/genres_original
│   ├── download_spectrograms.py <- espectrogrames (imatges) -> data/images_original
│   └── download_fma_subset.py   <- subconjunt FMA (test fora de distribució, W4)
├── data/                        <- NO es puja a GitHub (el crea cada membre amb els scripts)
├── W1/                          <- Setmana 1: neteja + baseline (k=10, partició 80/20)
│   ├── boaw_pipeline.py
│   ├── main.py
│   └── README.md
├── W2/                          <- Setmana 2: train/val/test, k, finestra, confiança, classificadors
│   ├── src/                     <- codi reutilitzable (neteja, features, BoAW, partició, avaluació)
│   ├── experiments/             <- un script per decisió + utilitats
│   │   ├── 00_run_all.py        <- executa tot W2 (mfcc, mel, img) i la comparació
│   │   ├── 01_sweep.py          <- D3/D4: k, finestra (n_fft, solapament)
│   │   ├── 02_confidence.py     <- D5: confiança, top-k, fiabilitat
│   │   ├── 03_classifiers.py    <- D6: RF, NB, kNN, LogReg, SVM
│   │   ├── 04_compare_features.py <- D4: comparació MFCC vs log-mel vs imatge
│   │   ├── _common.py, sweep_plots.py  <- rutes, selecció de la millor configuració i gràfiques
│   ├── results/                 <- CSV i gràfiques generats, una subcarpeta per secció (sí que es pugen)
│   │   ├── split.json           <- partició train/val/test fixa
│   │   ├── sweep/<feature>/     <- 01_sweep.py: CSV, ranking, anàlisi i gràfiques (feature = mfcc, mel, img)
│   │   ├── confidence/<feature>/<- 02_confidence.py
│   │   ├── classifiers/<feature>/ <- 03_classifiers.py: mètriques, matrius de confusió, comparació
│   │   └── comparison/          <- 04_compare_features.py: MFCC vs log-mel vs imatge
│   └── README.md
├── W3/                          <- Setmana 3: tres blocs (cadascun amb el seu README)
│   ├── README.md
│   ├── BlocA/                   <- ✅ Refinament del classificador (mateixos experiments que W2)
│   │   ├── src/                 <- config, neteja, features (MFCC, mel, imatge-SIFT), data (K-fold), boaw, cv, pipeline
│   │   ├── experiments/
│   │   │   ├── 00_run_all.py         <- executa tot (mfcc, mel, img) i la comparació
│   │   │   ├── 01_sweep.py           <- D7/D8: k, finestra, solapament (K-fold)
│   │   │   ├── 02_confidence.py      <- confiança, top-k, fiabilitat (out-of-fold)
│   │   │   ├── 03_classifiers.py     <- D10: LogReg, RF, SVM ajustats (K-fold imbricat)
│   │   │   ├── 04_compare_features.py<- MFCC vs log-mel vs imatge-SIFT
│   │   │   └── inspect_image.py, _common.py, sweep_plots.py
│   │   ├── results/             <- sweep/ confidence/ classifiers/ comparison/ (una carpeta per característica)
│   │   └── README.md
│   ├── BlocB/                   <- (pendent) entrenament no supervisat; reutilitza BlocA/src
│   └── BlocC/                   <- ✅ Split per artista sobre FMA (hiphop, pop, rock), mateix format que el Bloc A
│       ├── src/                 <- config, metadata, cleaning (MP3), split (per artista), data (K-fold agrupat), features, boaw, cv, pipeline
│       ├── experiments/
│       │   ├── 01_split_per_artista.py <- crea results/split.json (70/15/15 per artista) + informe
│       │   └── _common.py
│       ├── results/             <- split.json i split/ (informe, taules, gràfiques)
│       └── README.md
└── W4/                          <- Setmana 4 (pendent): test fora de distribució + producte final
```

#### Dades

| Dades | Font | Script |
| ------ | ------ | ------ |
| Àudio GTZAN (1000 clips de 30 s, 10 gèneres) | [Kaggle · GTZAN Dataset](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification/data) | `descarregar_dades/download_data.py` |
| Espectrogrames (imatges) del mateix dataset | idem | `descarregar_dades/download_spectrograms.py` |
| Subconjunt FMA (W3-Bloc C i W4) | [Free Music Archive](https://github.com/mdeff/fma) | `descarregar_dades/download_fma_subset.py` |

**No es pugen les dades al repositori.** Cal un token de Kaggle ([https://www.kaggle.com/settings](https://www.kaggle.com/settings) → *Create New Token* → `~/.kaggle/kaggle.json`; a Windows `C:\Users\<usuari>\.kaggle\`). Els dos scripts de GTZAN baixen el mateix zip (~1.2 GB) i guarden el resultat a `data/`.

Nota coneguda: `jazz/jazz.00054.wav` està corrupte; la neteja automàtica el descarta (queden 999 clips).

#### Instal·lació i reproducció

```bash
pip install -r requirements.txt            # o: conda env create -f environment.yml
python descarregar_dades/download_data.py
python descarregar_dades/download_spectrograms.py   # necessari per a la imatge (característica img, W2 i W3)

# Setmana 1 (baseline)
python W1/main.py

# Setmana 2 (des de l'arrel del repositori)
python W2/experiments/00_run_all.py            # TOT: sweep + confiança + classificadors per a mfcc, mel i img + comparació
python W2/experiments/00_run_all.py --quick    # versió ràpida (graella petita) per provar que funciona

# O pas a pas, per a cada característica (--feature mfcc | mel | img):
python W2/experiments/01_sweep.py --feature mfcc --seeds 3   # D3/D4: k i finestra, sobre validation
python W2/experiments/02_confidence.py --feature mfcc        # D5: usa la millor configuració del sweep
python W2/experiments/03_classifiers.py --feature mfcc       # D6: usa la millor configuració del sweep
python W2/experiments/04_compare_features.py                 # D4: comparació MFCC vs log-mel vs imatge

# Refer només les gràfiques d'un sweep ja executat (no recalcula res):
python W2/experiments/01_sweep.py --feature mfcc --plots-only

# Setmana 3 · Bloc A (des de l'arrel del repositori)
python W3/BlocA/experiments/00_run_all.py --quick   # prova ràpida
python W3/BlocA/experiments/00_run_all.py           # complet: escombrat K-fold + confiança + classificadors ajustats + comparació (mfcc, mel, img)

# Setmana 3 · Bloc C (des de l'arrel del repositori)
python descarregar_dades/download_fma_subset.py     # àudio FMA -> data/fma_subset (si no el teniu)
python W3/BlocC/experiments/01_split_per_artista.py # split per artista (70/15/15) + informe -> W3/BlocC/results/
```

`02_confidence.py` i `03_classifiers.py` agafen **automàticament la millor configuració** del sweep de la característica
triada; es pot forçar amb `--n_fft`, `--overlap` i `--k`. Cada resultat porta un `config.json` amb la configuració usada.

La primera execució de cada configuració de finestra calcula les característiques i les desa a `W2/cache/` (`W3/BlocA/cache/` per a W3); les següents són immediates.
Detalls del Bloc A: [`W3/BlocA/README.md`](W3/BlocA/README.md).

#### Metodologia de validació

##### W2

* Partició **estratificada 70 / 15 / 15** (`train` / `validation` / `test`), desada a `W2/results/split.json` perquè tothom usi exactament els mateixos fitxers.
* Els hiperparàmetres (`k`, finestra, `C`, `gamma`...) es trien **només a validation**.
* **Test no es toca** fins a l'avaluació final.
* El diccionari acústic (escalat + K-Means) s'ajusta **només amb frames de train**.

##### W3 · Bloc A

* **El test és el mateix que a W2** (`W2/results/split.json`) i continua sense tocar-se.
* Sobre train+validation (≈ 85% de les pistes) es fa **K-fold estratificat (K=5)**, amb els **mateixos folds** per a totes les configuracions (comparacions aparellades).
* El diccionari acústic (escalat + K-Means) es **reajusta dins de cada fold**, només amb frames del train del fold.
* L'ajust de classificadors (A4) usa **K-fold imbricat**: cerca interior de 3 folds dins de cada fold exterior.

##### W3 · Bloc C (FMA, split per artista)

* Subconjunt FMA (3000 clips: hiphop, pop, rock) amb metadades d'artista (`fma_subset_metadata.csv`).
* **Es reparteixen artistes, no pistes**: 70 / 15 / 15 de pistes i mateixa proporció de gèneres a cada conjunt (`W3/BlocC/results/split.json`, mateix format que el de W2). Cap artista és a dos conjunts.
* K-fold (5) sobre train+validation amb `StratifiedGroupKFold` (agrupat per artista); el diccionari es reajusta dins de cada fold, com al Bloc A.
* Les dades surten en el mateix format que les d'entrada del Bloc A (`get_valid_files`, `get_data`, `get_bovw_dataset`), de manera que es reutilitzen els mateixos experiments.

##### Limitacions conegudes

* GTZAN conté repeticions i múltiples clips del mateix artista, i **no té metadades d'artista**: no es pot partir per artista. Els resultats dins de GTZAN poden ser optimistes; el Bloc C de W3 (FMA, split per artista) i el test fora de distribució de W4 quantificaran quant. **K-fold no soluciona aquesta fuga.** El Bloc C (FMA) sí que té artista i parteix per artista.
* Amb ~150 pistes a validation (W2), diferències d'1-3 punts d'accuracy són soroll; K-fold (W3) redueix aquest soroll però els folds no són independents: «supera el soroll» (|Δ| > 2·EE) és un criteri orientatiu.
* Triar la millor de moltes configuracions sobre les mateixes dades infla lleugerament el resultat; per això les xifres de validation/K-fold no són una estimació final (el test queda reservat).

--------------------------------------------------------------------------------

### Resum de resultats de la Setmana 2

| | Resultat (validation, 150 pistes, soroll ≈ ±7 punts) |
| ------ | ------ |
| Millora respecte a W1 | `k=10` → `k=500` i finestra 2048 → 512: **0.507 → 0.718** (MFCC, Random Forest) |
| Paràmetre més important | `k` (mida del vocabulari); la finestra curta ajuda poc; el solapament no té efecte clar |
| MFCC vs log-mel | Empat (0.718 vs 0.711); MFCC és més compacte |
| Espectrograma-imatge | ≈ 12 punts pitjor (0.591) |
| Classificadors | SVM ≈ regressió logística ≈ Random Forest (0.71-0.75 a MFCC); kNN i Naive Bayes clarament pitjors |
| Confiança | Top-3 ≈ 96% (MFCC); probabilitats del RF sota-confiades (ECE ≈ 0.25) |
| Pendent | Ampliar la graella (k, n_fft), calibrar probabilitats, ajustar hiperparàmetres amb CV, revisar les imatges, gèneres més confosos |

### Resum de resultats de la Setmana 3 · Bloc A

> ⏳ **Pendent d'executar amb GTZAN.** El codi és el de W2 amb els canvis de la guia i està provat de punta a punta
> (amb dades sintètiques). Cal executar `python W3/BlocA/experiments/00_run_all.py` i omplir aquesta taula amb els
> `analisi.md` de `W3/BlocA/results/`.

| | Resultat (K-fold 5 sobre train+val, mitjana ± std entre folds) |
| ------ | ------ |
| Imatge: SIFT vs columnes (W2: 0.591) | _pendent_ (`results/sweep/img/`, `results/comparison/`) |
| Millor k i finestra (MFCC) | _pendent_ (`results/sweep/mfcc/analisi.md`) |
| MFCC vs log-mel vs imatge | _pendent_ (`results/comparison/analisi.md`) |
| Confiança (out-of-fold) | _pendent_ (`results/confidence/<feature>/`) |
| Classificadors ajustats | _pendent_ (`results/classifiers/<feature>/analisi.md`) |

### Resum de resultats de la Setmana 3 · Bloc C

| | Resultat |
| ------ | ------ |
| Split per artista (FMA, 3000 pistes, 932 artistes) | train 2100 / val 450 / test 450 (70.0 / 15.0 / 15.0%), 700/150/150 pistes per gènere a cada conjunt; **0 artistes compartits** |
| Fuga amb un split aleatori per pistes | 80.9% de val i 78.9% de test tindrien l'artista a train |
| Accuracy amb split per artista | _pendent_ (cal executar el pipeline d'A sobre FMA) |

--------------------------------------------------------------------------------

### Decision log

#### D1 · Neteja del dataset i selecció de l'estratègia de partició (Setmana 1)

**Problem.** El dataset GTZAN conté arxius corruptes. Calia decidir com filtrar les dades abans d'extreure característiques i quina estratègia de partició aplicar per construir el primer model funcional.  
**Hypothesis.** Una inspecció prèvia detecta i descarta fitxers corruptes. Després, un Random Split (80% Train i 20% Test) estableix una línia base de rendiment sobre la qual mesurar millores futures.  
**Experiment.** Es fa una neteja i estudi preliminar que verifica la integritat de la lectura, la durada, la freqüència de mostreig, el nombre de canals, l'absència de valors i els llindars d'energia. Link: [W1/boaw_pipeline.py](W1/boaw_pipeline.py)  
**Result.** La neteja ha descartat un fitxer corrupte (`jazz.00054.wav`) deixant un dataset amb 999 fitxers.

| Opció | Fitxers vàlids | Risc de fuga per artista | Notes |
| ------ | ------ | ------ | ------ |
| Neteja manual (indicant al programa quin és el fitxer corrupte) i split 80/20 | 999 | Alt | L'execució no falla, ja que li fem descartar el fitxer corrupte, però si hi ha algun altre fitxer malmès que desconeixem, no el sabrà trobar. |
| Neteja automàtica de fitxers corruptes i split 80/20 | 999 | Alt | L'execució no falla, ja que descarta fitxers corruptes. |

**Decision.** Mantenir la neteja automatitzada pot prevenir de possibles errors futurs. Si tinguéssim més temps compararíem el random split amb altres valors com 90/10.  
**Owner.** Amal, Júlia i Mar.

--------------------------------------------------------------------------------

#### D2 · Model amb Bag of Audio Words (Setmana 1)

**Problem.** Cal transformar els senyals d'àudio en representacions vectorials per entrenar el model.  
**Hypothesis.** Extreure 20 coeficients MFCC per frame, agrupar-los en 10 clústers mitjançant k-means i representar cada cançó com un histograma de freqüències (BoAW) permet superar l'atzar del 10% d'accuracy.  
**Experiment.** Extracció (20 MFCC a 22.050 Hz), diccionari acústic (K-Means amb `k=10`, només amb train) i classificació d'histogrames BoAW normalitzats amb un Random Forest (200 arbres), amb memòria cau en disc. Link: [W1/main.py](W1/main.py), [W1/boaw_pipeline.py](W1/boaw_pipeline.py)  
**Result.** El pipeline genera la matriu de confusió a `W1/cache/matriu_confusio.png`.
<!-- REVISAR: el Macro F1 coincideix exactament amb l'accuracy; comproveu-ho amb classification_report. -->

| Configuració | Accuracy | Macro F1-score | Notes |
| ------ | ------ | ------ | ------ |
| Atzar (10 classes balancejades) | 10% | 0.10 | Classificació a l'atzar, sense un model d'entrenament previ. |
| MFCC (20) + BoAW (k=10) + Random Forest | 46.5% | 0.465 | Model entrenat amb partició 80/20. |

**Decision.** El model entrenat dona resultats superiors a una classificació aleatòria. Per tant, tot i que els resultats no són gaire bons, el BoAW fa que les cançons es classifiquin millor. Amb més temps provarem altres maneres de classificar i altres paràmetres del vocabulari (`k`) i de la finestra.  
**Owner.** Amal, Júlia i Mar.

--------------------------------------------------------------------------------

#### D3 · Mida del vocabulari (`k`) i de la finestra MFCC (Setmana 2)

**Problem.** A W1 vam fixar `k=10` i una finestra per defecte sense cap evidència. Un histograma de només 10 dimensions pot ser massa pobre per distingir 10 gèneres, i la mida de la finestra decideix quanta informació temporal té cada frame.  
**Hypothesis.** Augmentar `k` millora l'accuracy fins que se satura (a partir d'un cert `k` els clústers només separen soroll i el model sobreajusta). Una finestra més llarga (`n_fft` 2048-4096) hauria de captar millor el timbre, i un solapament alt (50-75%) hauria d'aportar més frames per pista.  
**Experiment.** Escombrat sobre **validation** amb $k \in \{10, 50, 100, 200, 500\}$, $n_{\text{fft}} \in \{512, 1024, 2048, 4096\}$ i solapament $\in \{0, 25, 50, 75\}\%$ (80 configuracions), Random Forest fix, 3 llavors per configuració. Link: [W2/experiments/01_sweep.py](W2/experiments/01_sweep.py)  
**Result.** Dades i gràfiques a `W2/results/sweep/mfcc/` (`01_k.png`, `02a/02b_finestra_*.png`, `03a/03b_*.png`, `04a/04b_matriu_*.png`, `05a/05b_3d_*.png`, `analisi.md`). El soroll de la validació (150 pistes) és ≈ ±3.7 punts d'error estàndard, és a dir, diferències de menys de ~7 punts no es poden distingir.

*Efecte de `k` (només varia `k`; finestra fixa `n_fft=2048`, solapament 50%):*

| k | MFCC · Val accuracy (mitjana ± std) | MFCC · Macro F1 | Log-mel · Val accuracy |
| ------ | ------ | ------ | ------ |
| 10 (referència W1) | 0.507 ± 0.044 | 0.496 | 0.491 |
| 50 | 0.627 ± 0.000 | 0.622 | 0.593 |
| 100 | 0.676 ± 0.010 | 0.670 | 0.627 |
| 200 | 0.651 ± 0.021 | 0.646 | 0.644 |
| 500 | 0.680 ± 0.012 | 0.674 | 0.658 |

*Efecte de la finestra (millor `k` de cada cel·la; mitjana dels 4 solapaments):*

| n_fft | MFCC | Log-mel |
| ------ | ------ | ------ |
| 512 (23 ms) | 0.707 | 0.696 |
| 1024 | 0.705 | 0.684 |
| 2048 | 0.687 | 0.666 |
| 4096 (186 ms) | 0.684 | 0.623 |

* **`k` és el que més pesa:** de `k=10` a `k=100` l'accuracy MFCC puja ≈ 17 punts (supera el soroll). De `k=100` a `k=500` només +0.4 punts (dins del soroll). Amb log-mel segueix pujant lentament fins a 500 (+3.1 punts des de 100, dins del soroll).
* **La finestra té un efecte menor però consistent:** `n_fft=512` és igual o millor que `4096` en els 4 solapaments, tant a MFCC (+2.3 punts de mitjana) com a log-mel (+7.3 punts, aquí sí supera el soroll). Amb `k=500` fix, el rang per mida de finestra és 3.8 punts a MFCC (dins del soroll) i 9.6 a log-mel (supera el soroll).
* **El solapament no té un efecte clar:** el rang és de 2.0 punts (MFCC) i 2.7 (log-mel), dins del soroll.
* **Millor configuració:** `k=500, n_fft=512, solapament 50%` → **0.718 ± 0.019** (Macro F1 0.714); log-mel, mateixa configuració, 0.711 ± 0.015. Millora de ≈ +21 punts sobre la referència de W1 (`k=10`, `2048`, 50%: 0.507).
* **Dues advertències:** (1) el millor valor és a la **vora de la graella** tant en `k` (500 és el màxim) com en `n_fft` (512 és el mínim): l'òptim real pot ser fora del rang provat. (2) Escollir el millor de 80 configuracions sobre la mateixa validació infla lleugerament el resultat (*winner's curse*); les configuracions properes al màxim són indistingibles. A més, `n_fft` i solapament canvien alhora el nombre de frames per pista (≈ 2.583 a 512/50% vs. ≈ 322 a 4096/50%), de manera que no podem separar «finestra curta» de «més frames».
* Una desviació estàndard exactament 0.000 a `k=50` (MFCC) és poc habitual amb 3 llavors diferents: convé comprovar les 3 files a `sweep_mfcc.csv`.

| Configuració | Val accuracy (mitjana ± std) | Val Macro F1 | Notes |
| ------ | ------ | ------ | ------ |
| `k=10, n_fft=2048, 50%` (referència W1) | 0.507 ± 0.044 | 0.496 | |
| `k=100, n_fft=2048, 50%` | 0.676 ± 0.010 | 0.670 | Gairebé tota la millora ja és aquí |
| `k=500, n_fft=512, 50%` (millor) | 0.718 ± 0.019 | 0.714 | Vora de la graella; indistingible de les veïnes |

**Decision.** La hipòtesi sobre `k` es confirma parcialment (la millora és molt gran fins a `k≈100`; després se satura a MFCC però no del tot a log-mel). La hipòtesi sobre la finestra **no** es confirma: finestres curtes funcionen igual o millor que les llargues i el solapament no ajuda de manera clara. Per a W3 usarem **`k=500`, `n_fft=512`, solapament 50%** perquè és la millor configuració mesurada, sabent que els veïns són estadísticament indistingibles. Pròxims passos: ampliar la graella (`k` = 1000, 2000; `n_fft` = 256) i repetir fixant el `hop` per separar l'efecte de la mida de finestra del nombre de frames.  
**Owner.** *(assignar)*

--------------------------------------------------------------------------------

#### D4 · Tipus de característiques: MFCC vs. espectrograma (Setmana 2)

**Problem.** Els MFCC són un resum comprimit de l'espectre. Cal saber si perdem informació útil respecte a usar directament l'espectrograma.  
**Hypothesis.** Un log-mel-espectrograma (40 bandes) conserva més informació que 20 MFCC i podria donar un accuracy igual o superior amb el mateix BoAW, a costa de vectors més grans.  
**Experiment.** Mateix escombrat de `k` i finestres, mateixa partició i mateix classificador amb `--feature mfcc`, `--feature mel` (calculat de l'àudio) i `--feature img` (imatges de Kaggle; només varia `k`, 3 llavors), seguit d'una comparació directa. Link: [W2/experiments/01_sweep.py](W2/experiments/01_sweep.py), [W2/experiments/04_compare_features.py](W2/experiments/04_compare_features.py)  
**Result.** Sweeps individuals a `W2/results/sweep/{mfcc,mel,img}/` i comparació a `W2/results/comparison/` (`comparacio.csv`, `01_millor_per_caracteristica.png`, `02_corbes_k.png`, `03_efecte_finestra.png`, `04_classificadors_per_caracteristica.png`, `05_top_k_per_caracteristica.png`, `06_f1_per_genere.png`, `analisi.md`).

| Característica | Millor configuració (`n_fft`, `ov`, `k`) | Val accuracy (mitjana ± std) | Val Macro F1 | Notes |
| ------ | ------ | ------ | ------ | ------ |
| MFCC (20) | 512, 50%, 500 | 0.718 ± 0.019 | 0.714 | |
| Log-mel (40) | 512, 50%, 500 | 0.711 ± 0.015 | 0.707 | Empat amb MFCC: +0.7 punts, marge ≈ ±10 |
| Imatge d'espectrograma (64) | —, —, 50 | 0.591 ± 0.023 | 0.591 | 12 punts per sota de log-mel: supera el soroll |

* **MFCC i log-mel són indistingibles** (0.7 punts de diferència, molt dins del soroll), i tots dos prefereixen la mateixa finestra i el mateix `k`. La hipòtesi que log-mel superaria MFCC **no es confirma**. MFCC té la mateixa precisió amb la meitat de dimensions per frame (20 vs. 40).
* **La imatge és clarament pitjor** (≈ −12 punts) i només necessita `k=50` (a `k=500` baixa a 0.578). Hipòtesis (no comprovades): la imatge té només 432 columnes per 30 s (≈ 69 ms per columna, contra ≈ 11.6 ms de salt a 512/50%), és una conversió colormap → grisos amb 64 bandes i podria tenir marges o eixos. Cal obrir-ne una per comprovar-ho.
* Cada característica s'ha comparat amb la seva millor configuració triada sobre la mateixa validació: optimisme semblant per a totes, però real.

**Decision.** **MFCC (20) és la representació principal** de W3: empata amb log-mel en precisió i és més compacta. Log-mel queda com a alternativa equivalent. La imatge es descarta com a entrada del classificador, tret que es corregeixin marges/colormap i es repeteixi l'experiment.  
**Owner.** *(assignar)*

--------------------------------------------------------------------------------

#### D5 · Nivells de confiança i errors (Setmana 2)

**Problem.** L'accuracy global no diu com de segur està el model. Volem saber amb quina confiança prediu, si quan falla la segona opció és la correcta i si les probabilitats són fiables.  
**Hypothesis.** Els errors es concentraran en gèneres acústicament propers (p. ex. rock/metal, country/blues) i, en aquests casos, la confiança serà baixa i la segona opció tindrà una probabilitat alta de ser la correcta.  
**Experiment.** Amb la millor configuració de cada característica (D3/D4), probabilitats del Random Forest (300 arbres) sobre validation: confiança quan encerta vs. quan falla, top-2/top-3 accuracy, diagrama de fiabilitat, corba accuracy-cobertura i parelles de gèneres més confoses. Link: [W2/experiments/02_confidence.py](W2/experiments/02_confidence.py)  
**Result.** Per a cada característica a `W2/results/confidence/<feature>/` (`resum.csv`, `01_histograma_confianca.png`, `02_fiabilitat.png`, `03_accuracy_cobertura.png`, `04_top_k.png`, `05_matriu_confusio.png`, `parelles_confoses.csv`).

| Característica | Top-1 | Top-2 | Top-3 | Confiança quan encerta | Confiança quan falla | 2a opció correcta quan falla | ECE |
| ------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ |
| MFCC (20) | 0.707 | 0.860 | 0.960 | 0.510 | 0.345 | 52% | 0.248 |
| Log-mel (40) | 0.720 | 0.887 | 0.933 | 0.492 | 0.346 | 60% | 0.269 |
| Imatge (64) | 0.560 | 0.760 | 0.833 | 0.464 | 0.309 | 45% | 0.166 |

* **Quan falla, sovint «gairebé encerta»:** la segona opció és la correcta en un 45-60% dels errors i el top-3 arriba al 93-96% amb les característiques d'àudio. Els errors són confusions entre pocs gèneres, no prediccions disperses. Això avala oferir una llista de 2-3 gèneres en el producte final.
* **La confiança és informativa però dèbil:** quan encerta és ≈ 0.50 i quan falla ≈ 0.35 (diferència de ≈ 0.15). La classe correcta rep només 0.16-0.18 de probabilitat quan el model falla, enfront de ≈ 0.31-0.35 de la triada: els vots dels arbres es reparteixen entre 2-3 gèneres.
* **Està mal calibrat per defecte, per sota-confiança:** la confiança mitjana és ≈ 0.46 amb una accuracy de 0.71 (MFCC). L'ECE (0.25-0.27) coincideix pràcticament amb aquesta diferència (accuracy − confiança mitjana ≈ 0.245 a MFCC, 0.269 a log-mel): gairebé tot l'error de calibratge és sistemàtic. És habitual en un Random Forest amb 10 classes (probabilitats = fracció de vots). L'ECE més baix de la imatge no indica millor calibratge: el model és menys precís i la seva confiança, més baixa, s'hi acosta.
* **Soroll d'un sol model:** amb les mateixes dades, el Random Forest de 300 arbres (D5) dona 0.560 a la imatge i el de 200 arbres (D6) 0.593: dues execucions poden diferir ≈ 3 punts.
* La hipòtesi sobre **quins gèneres** es confonen queda **pendent**: cal mirar `parelles_confoses.csv` i `05_matriu_confusio.png`.

**Decision.** Les probabilitats del Random Forest serveixen per **ordenar** gèneres i confiances, però no com a probabilitats reals. A W3 s'aplicarà un calibratge (isotònic o Platt) i el producte final mostrarà el top-3. Pendent: afegir les parelles de gèneres més confoses.  
**Owner.** *(assignar)*

--------------------------------------------------------------------------------

#### D6 · Classificador sobre els histogrames BoAW (Setmana 2)

**Problem.** A W1 només vam provar un Random Forest. No sabem si és el classificador adequat per a histogrames de baixa dimensió ni si sobreajusta.  
**Hypothesis.** Un SVM amb kernel RBF (histogrames estandarditzats, `C` i `gamma` triats a validation) superarà el Random Forest, i Gaussian Naive Bayes serà el més feble perquè els histogrames no són gaussians.  
**Experiment.** Random Forest, GaussianNB, kNN, regressió logística i SVM-RBF (graella de `C` i `gamma`) sobre els **mateixos histogrames BoAW** (StandardScaler + K-Means ajustats només amb frames de train; cada pista és un histograma normalitzat de `k` paraules) i la mateixa partició; `StandardScaler` addicional només per a kNN, regressió logística i SVM; només l'SVM s'ajusta (`C`, `gamma`) a validation, la resta tenen hiperparàmetres fixos. Es mesura també la diferència `train − validation` com a indicador de sobreajust. Cada característica, amb la seva millor configuració. Link: [W2/experiments/03_classifiers.py](W2/experiments/03_classifiers.py)  
**Result.** Per a cada característica a `W2/results/classifiers/<feature>/` (`metriques.csv`, `metriques_per_classe.csv`, `comparacio.png`, `svm_graella.csv/.png`, `matriu_<model>.png/.csv` i `config.json`).

| Classificador | MFCC (k=500) | Log-mel (k=500) | Imatge (k=50) | Notes |
| ------ | ------ | ------ | ------ | ------ |
| SVM-RBF | **0.753** (C=10, γ=scale) | 0.680 | 0.593 (C=10, γ=0.01) | L'únic ajustat a validació |
| Regressió logística | 0.747 | 0.680 | 0.480 | C=1 fix |
| Random Forest (200) | 0.707 | **0.720** | **0.593** | Sense escalat |
| kNN (k=5) | 0.627 | 0.553 | 0.400 | |
| Gaussian NB | 0.547 | 0.520 | 0.440 | |

* **No hi ha un guanyador clar entre SVM, regressió logística i Random Forest:** a MFCC difereixen ≤ 4.7 punts, a log-mel ≤ 4 punts i a imatge SVM i RF empaten; tot dins del soroll (≈ ±7 punts). L'ordre canvia d'una característica a l'altra.
* **kNN i Gaussian NB són clarament pitjors** (12-21 punts per sota del millor), tret de la imatge on el pitjor és kNN (0.400, dins del soroll de NB 0.440).
* **Sobreajust molt gran:** amb `k=500` i ≈ 700 pistes d'entrenament, RF, SVM i regressió logística arriben a ≈ 0.999 d'accuracy a train (diferència 25-32 punts amb validation). A la imatge, `k=50`, la diferència és de 32-41 punts amb RF.
* **Cautela:** només l'SVM s'ha ajustat a validation (16 combinacions), de manera que el seu valor és lleugerament optimista; RF, regressió logística i kNN no s'han ajustat. Que la regressió logística sense ajustar iguali l'SVM suggereix que hi ha marge amb més regularització.

**Decision.** La hipòtesi «SVM supera RF» **no es confirma** (només a MFCC i dins del soroll); la de «Gaussian NB és el més feble» es confirma a MFCC i log-mel. Descartem kNN i Gaussian NB. Per a W3 continuem amb **SVM-RBF, regressió logística i Random Forest** sobre MFCC, ajustant-ne els hiperparàmetres amb validació creuada sobre train (no només amb validation) i amb més regularització per reduir el sobreajust.  
**Owner.** *(assignar)*

--------------------------------------------------------------------------------

#### D7 · Imatge: patrons 2D amb SIFT en lloc de columnes (Setmana 3 · Bloc A)

**Problem.** A W2 l'espectrograma-imatge rendia ≈ 12 punts pitjor que l'àudio (0.591 vs 0.711). Cada **columna** de la imatge (≈ 69 ms) es tractava com un frame, però una columna és un tall vertical sense context: els patrons (línies d'harmònics, atacs, textures) es perden.  
**Hypothesis.** Si en lloc de columnes es busquen **patrons 2D** (descriptors SIFT en una graella de punts) i el vocabulari s'entrena amb K-Means sobre aquests descriptors del train, l'histograma captarà estructura 2D i reduirà la diferència amb l'àudio.  
**Experiment.** Característica `img` canviada a SIFT, amb un interruptor `SIFT_MODE` (`"dens"`: punts fixos en graella, `SIFT_STEP=12`, `SIFT_SIZE=16`; `"detectat"`: punts d'interès detectats per SIFT) que es poden comparar executant l'escombrat un cop per mode; mateix BoAW, mateix Random Forest, mateix K-fold (5) que a la resta de característiques; només varia `k` ∈ {50, 100, 200, 500, 1000}. Comparació amb MFCC i log-mel (`04_compare_features.py`). Es comprova a `inspect_image.py` si les imatges tenen marges. Link: [W3/BlocA/experiments/01_sweep.py](W3/BlocA/experiments/01_sweep.py), [W3/BlocA/src/features.py](W3/BlocA/src/features.py)  
**Result.** ⏳ *Pendent d'executar.* Dades a `W3/BlocA/results/sweep/img/` i `W3/BlocA/results/comparison/`.

| Característica | Millor configuració | Accuracy K-fold (± std) | Macro F1 | Notes |
| ------ | ------ | ------ | ------ | ------ |
| Imatge · columnes (W2) | k=50 | 0.591 ± 0.023 (validació única) | 0.591 | referència |
| Imatge · SIFT | | | | |
| MFCC | | | | |
| Log-mel | | | | |

**Decision.** *(Completar amb `comparison/analisi.md`. Si SIFT no supera el soroll, mirar `exemple_imatge.png` per marges/eixos, ajustar `IMAGE_CROP` i repetir abans de descartar la imatge.)*  
**Owner.** *(assignar)*

--------------------------------------------------------------------------------

#### D8 · Finestra i k: graella reduïda i K-fold (Setmana 3 · Bloc A)

**Problem.** A W2 l'òptim era a la vora de la graella (k=500 màxim; n_fft=512 mínim) i n_fft/solapament canviaven alhora el nombre de frames per pista, de manera que no es podia separar «finestra curta» de «més frames». A més, la graella incloïa valors ja descartats (n_fft 2048-4096, solapament 0 i 25%).  
**Hypothesis.** (1) Augmentar k per sobre de 500 millora o confirma la saturació, i finestres de 256 competeixen amb 512. (2) Si l'avantatge de les finestres curtes ve només del nombre de frames, finestres diferents amb el **mateix hop** rendiran igual.  
**Experiment.** Mateix escombrat que a W2 amb Random Forest fix, però amb K-fold (5) i graella reduïda: k ∈ {200, 500, 1000, 2000}, n_fft ∈ {256, 512, 1024}, solapament ∈ {50, 75}% (24 configuracions) per a MFCC i log-mel. Els parells 256/50% ↔ 512/75% i 512/50% ↔ 1024/75% tenen el mateix hop (control). Link: [W3/BlocA/experiments/01_sweep.py](W3/BlocA/experiments/01_sweep.py)  
**Result.** ⏳ *Pendent d'executar.* Dades a `W3/BlocA/results/sweep/{mfcc,mel}/` (`analisi.md`, `ranking.csv`, `01_k.png`, `02a/02b`, `03a/03b`, `04a/04b`, `05a/05b`).

| Configuració | Accuracy K-fold (± std) | Notes |
| ------ | ------ | ------ |
| `k=500, n_fft=512, 50%` (millor de W2: 0.718 amb una validació) | | |
| Millor de W3 | | |
| Control de hop (parells) | | |

**Decision.** *(Completar amb `sweep/mfcc/analisi.md`: configuració que s'usa a D10 i al Bloc B; si l'òptim torna a ser a la vora, ampliar la graella.)*  
**Owner.** *(assignar)*

--------------------------------------------------------------------------------

#### D9 · K-fold en lloc d'una única validació (Setmana 3 · Bloc A)

**Problem.** Amb 150 pistes de validació l'error estàndard era ≈ ±3.7 punts: moltes diferències de W2 eren indistingibles del soroll, i només una part de les dades servia per avaluar.  
**Hypothesis.** K-fold (5) sobre train+validation avalua cada pista un cop (≈ 850 pistes), redueix el soroll de l'estimació i permet comparar configuracions de forma aparellada. El diccionari K-Means s'ha de reajustar dins de cada fold perquè no hi hagi fuga.  
**Experiment.** Tots els experiments de W3 (escombrat, confiança, classificadors) usen els mateixos 5 folds estratificats sobre train+validation; el **test és el de W2 i no es toca**. La configuració `k=500, n_fft=512, 50%` forma part de la graella de D8, així que es pot comparar directament amb el 0.718 de W2. Link: [W3/BlocA/src/data.py](W3/BlocA/src/data.py), [W3/BlocA/src/cv.py](W3/BlocA/src/cv.py)  
**Result.** ⏳ *Pendent d'executar.* Es veu a `sweep/mfcc/analisi.md` (error estàndard binomial amb ≈ 850 pistes i std entre folds).

| | W2 (una validació) | W3 (K-fold) |
| ------ | ------ | ------ |
| Pistes per avaluar | 150 | ≈ 850 |
| Error estàndard binomial | ≈ ±3.7 pts | |
| `k=500, n_fft=512, 50%` | 0.718 | |

**Decision.** *(Completar. Recordar que K-fold no elimina la fuga per artista de GTZAN: només el Bloc C la mesura.)*  
**Owner.** *(assignar)*

--------------------------------------------------------------------------------

#### D10 · Ajust dels 3 millors classificadors amb K-fold imbricat (Setmana 3 · Bloc A)

**Problem.** A W2 només l'SVM s'havia ajustat (16 combinacions a validation, gamma absoluta que mai va explorar per sota de `scale`), RF i regressió logística tenien hiperparàmetres fixos i el sobreajust era enorme (train ≈ 0.999 vs val ≈ 0.70-0.75).  
**Hypothesis.** Més regularització (C petit a la regressió logística, `min_samples_leaf`/`max_features` al RF, gamma més petita a l'SVM) reduirà la diferència train−val i millorarà l'accuracy uns quants punts, sobretot a l'SVM, que mai es va ajustar amb una gamma ben escalada.  
**Experiment.** Sobre la millor configuració de D8, Regressió logística, Random Forest i SVM-RBF (kNN i Naive Bayes descartats a D6). K-fold exterior (5) i cerca d'hiperparàmetres interior de 3 folds (**imbricat**), de manera que l'accuracy «ajustat» no és optimista per la cerca. Es compara «default» (W2) amb «ajustat» per fold, de forma aparellada. Link: [W3/BlocA/experiments/03_classifiers.py](W3/BlocA/experiments/03_classifiers.py). També s'executa la confiança amb prediccions out-of-fold ([02_confidence.py](W3/BlocA/experiments/02_confidence.py)).  
**Result.** ⏳ *Pendent d'executar.* Dades a `W3/BlocA/results/classifiers/<feature>/` (`metriques.csv`, `hiperparametres_per_fold.json`, `best_hyperparams.json`, `comparacio.png`, `analisi.md`) i `results/confidence/<feature>/`.

| Classificador | Default (± std) | Ajustat (± std) | Δ aparellat (pts) | Train−val ajustat | Notes |
| ------ | ------ | ------ | ------ | ------ | ------ |
| Regressió logística | | | | | |
| Random Forest | | | | | |
| SVM-RBF | | | | | |

**Decision.** *(Completar. Si els hiperparàmetres triats canvien molt entre folds, la superfície és plana i cal dir-ho. Triar el model/hiperparàmetres per a B i W4 a partir de `best_hyperparams.json`.)*  
**Owner.** *(assignar)*

--------------------------------------------------------------------------------

#### D11 · Com reutilitza el Bloc B el processament del Bloc A (Setmana 3)

**Problem.** L'entrenament no supervisat (Bloc B) ha de treballar amb la mateixa representació que el classificador, sense duplicar codi ni triar una configuració diferent.  
**Hypothesis.** El Bag of Audio Words ja converteix cada cançó en un vector; l'aprenentatge no supervisat (K-Means, aglomeratiu, GMM) pot treballar directament sobre aquests histogrames amb la millor configuració de D8. El diccionari és no supervisat, de manera que es pot ajustar amb frames de train+validation sense etiquetes ni test.  
**Experiment.** `W3/BlocA/src/pipeline.py` exposa `get_bovw_dataset(feature)`: retorna histogrames de totes les pistes, etiquetes (només per avaluar els clústers), els mateixos folds i la configuració usada. Provat amb dades sintètiques. Link: [W3/BlocA/src/pipeline.py](W3/BlocA/src/pipeline.py)  
**Result.** Funciona i s'usa igual des de qualsevol bloc (`sys.path.insert(0, "W3/BlocA")`; exemple a `W3/BlocA/README.md`).  
**Decision.** El Bloc B importa `src.pipeline` d'A en lloc de copiar-lo. Si cal validar el clustering per folds, es reajusta el diccionari dins de cada fold amb `src/cv.py`. El Bloc C tindrà un `src/` propi perquè canvien la càrrega de dades i la partició (per artista).  
**Owner.** *(assignar)*

--------------------------------------------------------------------------------

#### D12 · Split per artista sobre FMA (Setmana 3 · Bloc C)

**Problem.** Si cançons del mateix artista són a train i a validation/test, el model pot reconèixer l'artista i no el gènere, i l'accuracy surt inflada. GTZAN no té metadades d'artista, de manera que no es pot partir per artista (D1, D9).  
**Hypothesis.** Amb les metadades d'artista de FMA es pot construir una partició 70/15/15 (com al Bloc A) on cap artista és a dos conjunts, mantenint la proporció de gèneres a cada conjunt, tot i que els artistes tenen mides molt diferents (1-68 pistes). Un split aleatori per pistes, en canvi, tindria fuga per artista en la majoria de pistes de validation i test.  
**Experiment.** Es reparteixen **artistes** (no pistes) amb un greedy aleatoritzat + cerca local (300 reinicis) que minimitza el khi-quadrat entre les pistes de cada conjunt × gènere i l'objectiu 70/15/15. El K-fold (5) sobre train+validation és `StratifiedGroupKFold` agrupat per artista. Es comprova (asserció) que cap artista és a dos conjunts ni a train i validation d'un mateix fold, i es compara amb un split aleatori estratificat per pistes. Les dades es deixen en el mateix format que les del Bloc A (`get_valid_files`, `get_data`, `get_bovw_dataset`). Link: [W3/BlocC/experiments/01_split_per_artista.py](W3/BlocC/experiments/01_split_per_artista.py), [W3/BlocC/src/split.py](W3/BlocC/src/split.py), [W3/BlocC/src/data.py](W3/BlocC/src/data.py)  
**Result.** Dades a `W3/BlocC/results/split.json` i `W3/BlocC/results/split/` (`analisi.md`, `resum_conjunts.csv`, `resum_folds.csv`, `split_artistes.csv`, `01_composicio_conjunts.png`, `02_pistes_per_artista.png`). Xifres calculades només amb les metadades (3000 pistes); es refan executant l'script amb l'àudio descarregat.

| Conjunt | Pistes | % pistes | Artistes | hiphop / pop / rock |
| ------ | ------ | ------ | ------ | ------ |
| train | 2100 | 70.0% | 652 | 700 / 700 / 700 |
| val | 450 | 15.0% | 139 | 150 / 150 / 150 |
| test | 450 | 15.0% | 141 | 150 / 150 / 150 |

* **Cap artista compartit** entre train, val i test (0), ni entre train i validation de cap dels 5 folds (≈ 510 pistes i ≈ 158 artistes per fold de validació, 170 pistes per gènere).
* **El problema és real a FMA:** amb un split aleatori per pistes (mateixes fraccions, estratificat per gènere) el 80.9% de les pistes de validation i el 78.9% de les de test tindrien un artista que també és a train.
* Hi ha 932 artistes, 491 amb una sola pista; el més gran en té 68. 7 artistes tenen pistes a dos gèneres: es mantenen junts i cada pista conserva el seu gènere.
* La proporció de gèneres és exacta (700/150/150) gràcies als molts artistes petits; amb una altra llavor o menys artistes petits podria desviar-se uns quants clips.
* **Limitacions:** l'agrupament és pel nom d'artista (col·laboracions i àlies poden deixar fuga residual); només 3 gèneres (atzar 33%, no 10%), de manera que no es pot comparar numèricament amb GTZAN; no es controlen altres fonts de fuga (àlbum, sessió).

**Decision.** S'usa aquest split (`W3/BlocC/results/split.json`, llavor 42) com a partició fixa de FMA; el test no es toca fins a l'avaluació final i no es refà amb `--force`. Pendent: executar el pipeline del Bloc A sobre FMA (`BlocC/README.md`) i comparar l'accuracy amb un split aleatori per quantificar quant la inflava la fuga per artista.  
**Owner.** *(assignar)*

--------------------------------------------------------------------------------

#### Referències

* Tzanetakis, G. i Cook, P. (2002). *Musical genre classification of audio signals.* IEEE Transactions on Speech and Audio Processing.
* Defferrard, M. et al. (2017). *FMA: A Dataset for Music Analysis.* ISMIR.
* Dataset GTZAN (mirall de Kaggle): [https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification/data](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification/data)
