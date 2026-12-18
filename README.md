### Classificació de gènere musical amb Bag of Audio Words (GTZAN)

Projecte de grup · *Aprenentatge Computacional* · Universitat Autònoma de Barcelona · curs 2026-27  
**Equip:** Amal, Júlia i Mar · **Projecte 9:** *What should I listen to next?*

#### Objectiu

Classificar el gènere d'una cançó (10 gèneres) a partir del so, sense deep learning, i fer-ho amb un mètode que es pugui explicar i justificar: cada cançó es converteix en un histograma de «paraules acústiques» (Bag of Audio Words, BoAW) i un classificador clàssic en prediu el gènere. Les setmanes següents s'hi afegiran l'agrupament (clustering) i un recomanador de cançons similars.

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
│   ├── BlocA/                   <- Refinament del classificador (mateixos experiments que W2)
│   │   ├── src/                 <- config, neteja, features (MFCC, mel, imatge-SIFT), data (K-fold), boaw, cv, pipeline
│   │   ├── experiments/
│   │   │   ├── 00_run_all.py         <- executa tot (mfcc, mel, img) i la comparació
│   │   │   ├── 01_sweep.py           <- D7/D8: escombrat en 2 etapes (k fixa -> finestra o SIFT dens; després k)
│   │   │   ├── justifica_k_fixa.py   <- D8: per què k=1000 a l'etapa 1 (amb la graella completa anterior)
│   │   │   ├── 02_confidence.py      <- confiança, top-k, fiabilitat (out-of-fold)
│   │   │   ├── 03_classifiers.py     <- D10: LogReg, RF, SVM amb validació creuada simple per hiperparàmetre
│   │   │   ├── 04_compare_features.py<- MFCC vs log-mel vs imatge-SIFT
│   │   │   └── inspect_image.py, _common.py, sweep_plots.py
│   │   ├── results/             <- sweep/ confidence/ classifiers/ comparison/ (una carpeta per característica)
│   │   │   └── anterior_graella_completa/ <- resultats GTZAN del protocol anterior (graella completa + K-fold imbricat)
│   │   └── README.md
    ├── BlocB/                   <- Entrenament no supervisat (clustering); reutilitza BlocA/src
    │   ├── experiments/
    │   │   ├── 00_run_all.py         <- executa tot (mfcc, mel, img)
    │   │   ├── 01_sweep.py           <- D13: escombrat de 5 a 30 grups (K-Means, Ward, GMM, Espectral)
    │   │   ├── 02_confidence.py      <- D13: anàlisi probabilística GMM (diag) i heatmap grup × gènere
    │   │   ├── 03_classifiers.py     <- comparació directa a G=10 i projecció 2D t-SNE
    │   │   ├── 04_compare_features.py<- D13: impacte de Hellinger i PCA (30D) en MFCC, mel i img
    │   │   └── _common.py, sweep_plots.py
    │   ├── results/             <- sweep/ confidence/ classifiers/ compare_features/
    │   └── README.md
│   └── BlocC/                   <- Split per artista vs split aleatori sobre FMA (300 pistes: hiphop, pop, rock)
│       ├── main.py              <- punt d'entrada: 01 -> 02 -> 03 -> 04
│       ├── src/                 <- config, metadata, cleaning, split, data (artist/random), features, boaw, cv,
│       │                           sweep + sweep_plots (escombrat sense K-fold), models (graelles CV), pipeline, plots
│       ├── experiments/
│       │   ├── 01_split_per_artista.py <- results/split.json (70/15/15 per artista) + informe
│       │   ├── 02_sweep_i_models.py    <- per a split artist I random: escombrat sense K-fold + classificadors (CV simple)
│       │   ├── 03_comparacio_splits.py <- millor combinació de cada partició avaluada a train/val/test
│       │   └── 04_informe_i_checks.py  <- comprovacions de fuga + informe
│       ├── results/             <- split.json, split/, sweep/<partició>/, classifiers/<partició>/, comparacio/
│       │   └── anterior_graella_completa/ <- resultats del protocol anterior
│       └── README.md
│   └── results_definitius/      <- RESULTATS DEFINITIUS W2+W3 (només llegeix els CSV; no en recalcula cap)
│       ├── genera_grafics.py    <- regenera els 10 gràfics definitius
│       ├── ANALISI_RESULTATS.md <- anàlisi completa Blocs A, B i C + respostes metodològiques
│       └── 01_…10_*.png         <- k continu, n_fft continu, solapament, cost, MFCC vs Log-Mel, classificadors, confusió, B, C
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
python W3/BlocA/experiments/00_run_all.py           # complet: escombrat en 2 etapes + confiança + classificadors (CV) + comparació (mfcc, mel, img)
python W3/BlocA/experiments/00_run_all.py --sweep etapa1   # només l'etapa 1 (k fixa), per revisar-la abans de buscar k
python W3/BlocA/experiments/justifica_k_fixa.py     # justificació de la k fixa (llegeix results/anterior_graella_completa/)

# Setmana 3 · Bloc B (des de l'arrel del repositori)
python W3/BlocB/experiments/00_run_all.py --quick   # prova ràpida amb els grups 6, 10 i 14.
python W3/BlocB/experiments/00_run_all.py           # complet: mfcc, mel i img de 5 a 30 grups.
python W3/BlocB/experiments/00_run_all.py --sweep plots   # regenerar només les gràfiques de l'escombrat sense recalcular models

# Setmana 3 · Bloc C (des de l'arrel del repositori)
python descarregar_dades/download_fma_subset.py     # àudio FMA -> data/fma_subset (si no el teniu)
python W3/BlocC/main.py                             # split per artista + escombrat i classificadors (artist i random) + comparació + informe
python W3/BlocC/main.py --quick                     # prova ràpida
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
* **Calibració dels paràmetres de MFCC, log-mel i SIFT (escombrat, D8): SENSE K-fold.** Una sola partició train (70%) → validation (15%) de `split.json`: el diccionari i el Random Forest s'entrenen amb el train i l'accuracy es mesura a validation. El soroll és l'error estàndard binomial (≈ ±3.7 punts amb 150 pistes).
* **Classificadors (D10) i confiança: K-fold estratificat (K=5)** sobre train+validation (≈ 85% de les pistes), amb els **mateixos folds** per a tots els valors d'hiperparàmetres (comparacions aparellades).
* El diccionari acústic (escalat + K-Means) es **reajusta dins de cada fold**, només amb frames del train del fold.
* L'escombrat de la representació és en **dues etapes**, sense K-fold: (1) k fixa (1000) i es busca la finestra (àudio) o els paràmetres del SIFT dens (imatge); (2) amb les 5 millors configuracions es busca k (D8).
* L'ajust de classificadors usa **validació creuada simple per hiperparàmetre** (no imbricada): cada valor de la graella s'avalua amb els mateixos 5 folds i es comparen la mitjana i la desviació entre folds (D10). La mitjana del valor triat és lleugerament optimista; la xifra honesta és la del test (W4).

##### W3 · Bloc B (Clustering no supervisat)

* **Sense fuga cap al test:** Es treballa exclusivament sobre les **849 pistes** de `train + validation` (`W2/results/split.json`); el conjunt de `test` no es toca ni durant l'ajust del diccionari BoAW ni durant el clustering.
* **Avaluació externa vs. interna:** Les etiquetes de gènere **no s'utilitzen mai durant l'entrenament** dels models de clustering; només es fan servir a posteriori per calcular mètriques externes (ARI, NMI, Puresa) i la matriu `grup × gènere`.
* **Control de la dimensionalitat:** Els histogrames BoAW es transformen amb Hellinger (arrel quadrada + L2) i es comprimeixen a **30 components principals (PCA)** abans de calcular distàncies.

##### W3 · Bloc C (FMA, split per artista)

* Mostra reduïda de **300 pistes** de FMA (100 de hiphop, pop i rock; `W3/BlocC/results/comparacio/sample_300.csv`) amb metadades d'artista.
* **Es reparteixen artistes, no pistes**: 70 / 15 / 15 de pistes i mateixa proporció de gèneres a cada conjunt (`W3/BlocC/results/split.json`, mateix format que el de W2). Cap artista és a dos conjunts.
* Tot l'entrenament es fa **dues vegades**: amb el split per artista i amb un split aleatori estratificat (70/15/15), i es comparen les millors combinacions al test.
* Escombrat de paràmetres **sense K-fold** (train → validation de la partició), en dues etapes com al Bloc A (k fixa = 1000 → finestra; després k sobre les 5 millors).
* Classificadors amb **validació creuada simple** (5 folds sobre train+validation; agrupats per artista al split per artista, estratificats al random), sense imbricat.

##### Limitacions conegudes

* GTZAN conté repeticions i múltiples clips del mateix artista, i **no té metadades d'artista**: no es pot partir per artista. Els resultats dins de GTZAN poden ser optimistes; el Bloc C de W3 (FMA, split per artista) i el test fora de distribució de W4 quantificaran quant. **K-fold no soluciona aquesta fuga.** El Bloc C (FMA) sí que té artista i parteix per artista.
* Amb ~150 pistes a validation (W2), diferències d'1-3 punts d'accuracy són soroll; K-fold (W3) redueix aquest soroll però els folds no són independents: «supera el soroll» (|Δ| > 2·EE) és un criteri orientatiu.
* Triar la millor de moltes configuracions sobre les mateixes dades infla lleugerament el resultat; per això les xifres de validation/K-fold no són una estimació final (el test queda reservat).

--------------------------------------------------------------------------------

### Configuració final (W2 + W3) → fase final

> Anàlisi completa i gràfics: [`W3/results_definitius/ANALISI_RESULTATS.md`](W3/results_definitius/ANALISI_RESULTATS.md) · regenerar: `python W3/results_definitius/genera_grafics.py`

| Paràmetre | Valor triat | Per què (decisió) |
| ------ | ------ | ------ |
| Representació | **MFCC (20)** | 5-fold aparellat: guanya Log-Mel amb els 3 classificadors (+5.4 / +3.8 / +2.2 pts, 4/5 folds) (D14) |
| Finestra | **n_fft = 1024 (46 ms)** | Accuracy plana de 128 a 1024, baixa des de 2048; la més barata de la zona plana (D8, D14) |
| Solapament | **25%** | Sense efecte mesurable (rang ≤ 0.3 pts); cost ×1.33 vs ×2 i ×4; cobreix les vores de la finestra de Hann (D14) |
| Vocabulari | **k = 1000** | Pujada fins a k ≈ 500 i plateau fins a 3000 (W2+W3 units) (D8) |
| Classificador | **Regressió logística, C = 0.01** | 0.761 ± 0.030; empata amb SVM-RBF (0.756) i supera RF (+7.2 pts, 5/5 folds) (D10) |

Pendent abans de W4: reexecutar `python W3/BlocA/experiments/03_classifiers.py --feature mfcc --n_fft 1024 --overlap 0.25 --k 1000` (l'ajust de W3 es va fer amb 256/50%, k=3000; la diferència és dins del soroll però cal fer-ho per coherència).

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

| | Resultat (protocol nou, GTZAN) |
| ------ | ------ |
| Sweep etapa 1 (k=1000, 150 pistes) | MFCC: les 12 finestres indistingibles (0.653–0.720); Log-Mel 0.653–0.727; SIFT: `size` petit clarament millor (8 px: 0.647 vs 32 px: 0.507) |
| k (W2+W3 units, MFCC 1024/25%) | 0.471 (k=10) → 0.704 (k=500) → 0.707–0.713 (k=500–3000): plateau a partir de k ≈ 500 |
| Millor classificador 5-fold (849 pistes) | **MFCC + LogReg 0.761 ± 0.030** ≈ MFCC + SVM 0.756 ± 0.037 > RF 0.689; Log-Mel SVM 0.718; SIFT SVM 0.666 |
| MFCC vs Log-Mel | El sweep (màxim de 25, una validació) deia Log-Mel 0.753 vs 0.727; de mitjana empaten (0.702 vs 0.697). Amb 5-fold aparellat **MFCC guanya** amb els 3 classificadors |
| Ajust d'hiperparàmetres | ≤ 1.8 pts excepte SVM + Log-Mel (+4.5); LogReg i RF plans (rang ≈ 3 pts), SVM-RBF molt sensible (rang 27 pts) |
| Confiança (RF, out-of-fold) | Top-1 0.688 · top-3 0.905 (MFCC); sota-confiat (ECE ≈ 0.25) |

### Resum de resultats de la Setmana 3 · Bloc B

| | Resultat |
| ------ | ------ |
| Conjunt de dades i preprocessament | 849 pistes (`train + val`, sense tocar `test`); transformació Hellinger + PCA (30D) per mitigar la maledicció de la dimensionalitat (`results/compare_features/`) |
| Millor configuració MFCC | K-Means · G=10: ARI `0.2361` · NMI `0.3599` · Puresa `0.4358` · Silhouette `0.1442` (`results/sweep/mfcc/ranking.csv`)
| Millor configuració Log-mel | K-Means · G=11 (o `G=10`): ARI `~0.2335` · NMI `~0.366` · Puresa `~0.4605` · Silhouette `~0.1484` (`results/sweep/mel/ranking.csv`)
| Millor configuració Imatge (`img`) | `[Algorisme · G=6]`: ARI `0.2002` · NMI `0.3181` · Puresa `0.3875` · Silhouette `0.1438` (`results/sweep/img/ranking.csv`)
| Criteri d'aturada de grups ($G = 5\text{–}30$) | ARI màxim al voltant de $G = 10\text{–}12$; la Puresa i l'NMI continuen pujant fins a $G = 30$ (~0.55 i ~0.40) per sobrefragmentació, mentre l'ARI cau a `~0.16` (`01_metriques_per_grups.png`)
| Comparació d'algorismes ($G=10$) | Rendiment convergent a escala global; K-Means i Espectral mantenen millor cohesió (Silhouette `~0.15`) que Ward (`~0.125`), mentre K-Means lidera l'ARI al rang òptim (`results/classifiers/<feature>/`)
| Anàlisi de certesa GMM (`diag`) | El canvi de `full` a `diag` evita el col·lapse a certesa `1.00` (mitjana `0.98` a `mel`, $G=11$) i revela una cua de pistes frontereres (`0.55–0.95`) entre estils acústicament propers (`results/confidence/<feature>/`)
| Separabilitat per gènere (heatmap i t-SNE) | Classical i metal formen clústers molt purs; rock, country i blues es solapen per similitud tímbrica i rítmica (`01_heatmap_grup_genere.png` i `projeccio_2d_tsne.png`)

### Resum de resultats de la Setmana 3 · Bloc C

| | Resultat |
| ------ | ------ |
| Split per artista (FMA, 3000 pistes, 932 artistes) | train 2100 / val 450 / test 450 (70.0 / 15.0 / 15.0%), 700/150/150 pistes per gènere a cada conjunt; **0 artistes compartits** |
| Fuga amb un split aleatori per pistes | 80.9% de val i 78.9% de test tindrien l'artista a train |
| Mostra reduïda actual (300 pistes, 224 artistes) | train 210 / val 45 / test 45; 0 artistes compartits; amb split aleatori, 42.2% de val i 24.4% de test tenen l'artista a train |
| Comparació random vs artist (protocol anterior) | test: random 0.689 vs artist 0.489 (`W3/BlocC/results/comparacio/`, 45 pistes de test) |
| Comparació random vs artist (protocol nou: escombrat sense K-fold + CV simple, per a cada partició) | CV: el split per artista dona 1–5 pts menys als 6 parells model×representació; test: **random 0.711 vs artist 0.511** (+20 pts, EE ≈ 7 pts per xifra) |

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
**Owner.** Amal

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
**Owner.** Mar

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
**Owner.** Júlia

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
**Owner.** Amal

--------------------------------------------------------------------------------

#### D7 · Imatge: patrons 2D amb SIFT en lloc de columnes (Setmana 3 · Bloc A)

**Problem.** A W2 l'espectrograma-imatge rendia ≈ 12 punts pitjor que l'àudio (0.591 vs 0.711). Cada **columna** de la imatge (≈ 69 ms) es tractava com un frame, però una columna és un tall vertical sense context: els patrons (línies d'harmònics, atacs, textures) es perden.  
**Hypothesis.** Si en lloc de columnes es busquen **patrons 2D** (descriptors SIFT en una graella de punts) i el vocabulari s'entrena amb K-Means sobre aquests descriptors del train, l'histograma captarà estructura 2D i reduirà la diferència amb l'àudio.  
**Experiment.** Característica `img` canviada a SIFT, amb un interruptor `SIFT_MODE` (`"dens"`: punts fixos en graella, `SIFT_STEP=12`, `SIFT_SIZE=16`; `"detectat"`: punts d'interès detectats per SIFT) que es poden comparar executant l'escombrat un cop per mode; mateix BoAW i mateix Random Forest que a la resta de característiques. Amb el protocol nou (D8), l'etapa 1 escombra els paràmetres del SIFT dens (`step` ∈ {8, 12, 16} px × `size` ∈ {8, 16, 24, 32} px, amb k=1000) i l'etapa 2 busca k sobre les 5 millors combinacions. Comparació amb MFCC i log-mel (`04_compare_features.py`). Es comprova a `inspect_image.py` si les imatges tenen marges. Link: [W3/BlocA/experiments/01_sweep.py](W3/BlocA/experiments/01_sweep.py), [W3/BlocA/src/features.py](W3/BlocA/src/features.py)  
**Result.** ⏳ *Pendent d'executar.* Dades a `W3/BlocA/results/sweep/img/` i `W3/BlocA/results/comparison/`.

| Característica | Millor configuració | Accuracy K-fold (± std) | Macro F1 | Notes |
| ------ | ------ | ------ | ------ | ------ |
| Imatge · columnes (W2) | k=50 | 0.591 ± 0.023 (validació única) | 0.591 | referència |
| Imatge · SIFT dens (step 12, size 16; protocol anterior) | k=500 | 0.570 ± 0.040 | 0.560 | no supera les columnes de W2 |
| Imatge · SIFT dens (step/size escombrats) | | | | ⏳ pendent |
| MFCC | | | | |
| Log-mel | | | | |

**Decision.** *(Completar amb `comparison/analisi.md`. Si SIFT no supera el soroll, mirar `exemple_imatge.png` per marges/eixos, ajustar `IMAGE_CROP` i repetir abans de descartar la imatge.)*  
**Owner.** Amal

--------------------------------------------------------------------------------

#### D8 · Finestra, paràmetres del SIFT dens i k: escombrat en dues etapes (Setmana 3 · Bloc A)

**Problem.** L'escombrat amb la graella completa (k × n_fft × solapament, 5 folds, un K-Means per fold) era massa lent: 24-28 configuracions per característica, amb les k grans (1000-2000) com a part més cara. A més, l'òptim de MFCC tornava a ser a la vora (n_fft=256, el mínim) i els paràmetres del SIFT dens (`step=12`, `size=16`) no s'havien provat mai.  
**Hypothesis.** La interacció k × finestra és prou petita perquè, amb **k fixa** a un valor proper a l'òptim, el rànquing de finestres es mantingui i la millor finestra real quedi entre les **5 primeres**. Llavors n'hi ha prou de buscar la finestra (o els paràmetres del SIFT) amb k fixa i, després, buscar k només sobre aquestes 5.  
**Experiment.** **Sense K-fold**: tota la calibració es fa amb una sola partició train → validation (`split.json`; el test no es toca). El diccionari i el Random Forest s'entrenen amb el train i es mesura l'accuracy a validation; el K-fold es reserva per als classificadors (D10).
1. *Quina k fixar (`justifica_k_fixa.py`).* Amb la graella completa anterior (dades reals, 5 folds) es mesura, per a cada k candidata, la pèrdua respecte a la millor k de cada finestra, la correlació de Spearman del rànquing de finestres i si la millor finestra real queda al top 5. Criteri: la k més petita (més barata) que la deixa al top 5 a totes les característiques amb pèrdua mitjana < 1 punt.
2. *Etapa 1 (k = 1000 fixa).* Àudio: n_fft ∈ {128, 256, 512, 1024} × solapament ∈ {25, 50, 75}% (12 finestres; s'hi afegeix 128 perquè l'òptim era a la vora i 25% per veure la tendència). Imatge: SIFT dens `step` ∈ {8, 12, 16} × `size` ∈ {8, 16, 24, 32} (12 combinacions). Rànquing per accuracy a validation (± error estàndard binomial), diferència amb la millor i veredicte (|Δ| < 2·EE), frames per pista i temps.
3. *Etapa 2 (k).* Les 5 millors de l'etapa 1 × k ∈ {200, 500, 1000, 2000, 3000} (les de k=1000 es reutilitzen). La mateixa graella de k per a les tres característiques, de manera que les corbes es comparen directament (`results/sweep/k_tres_caracteristiques.png`).
Cost: 12 + 5×4 = 32 avaluacions per característica, davant de 12×5 = 60 si es fes la graella completa amb els mateixos rangs; i l'etapa 1 sola (12 avaluacions) ja dona la finestra. Link: [W3/BlocA/experiments/01_sweep.py](W3/BlocA/experiments/01_sweep.py), [justifica_k_fixa.py](W3/BlocA/experiments/justifica_k_fixa.py)  
**Result.** Justificació de la k fixa (graella completa anterior; [W3/BlocA/results/sweep/justificacio_k_fixa.md](W3/BlocA/results/sweep/justificacio_k_fixa.md) per a GTZAN i [W3/BlocC/results/sweep/justificacio_k_fixa.md](W3/BlocC/results/sweep/justificacio_k_fixa.md) per a FMA):

| k fixa candidata | GTZAN: millor finestra real al top 5 (MFCC / mel) | GTZAN: pèrdua mitjana | FMA: millor finestra al top 5 | FMA: pèrdua mitjana | Cost relatiu |
| ------ | ------ | ------ | ------ | ------ | ------ |
| 50 | (només imatge: 0.505 vs 0.570 amb k=500) | — | — | — | ×0.05 |
| 200 | sí / sí | 2.8 pts | 1/2 | 0.9 pts | ×0.2 |
| 500 | **no (última, 6/6)** / sí | 1.2 pts | sí / sí | 0.6 pts | ×0.5 |
| **1000** | **sí (1a) / sí (1a)** | **0.5 pts** | sí / sí | 0.4 pts | ×1 |
| 2000 | sí / sí | 0.5 pts | sí / sí | 0.1 pts | ×2 |

* k=50 o k ≤ 200 són massa petites: el vocabulari és pobre i perden 2-5 punts.
* k=500 seria la meitat de cara, i a FMA n'hi hauria prou, però a GTZAN-MFCC deixava la millor finestra real en **última** posició: l'etapa 2 no l'hauria recuperada.
* k=1000 és la més barata que compleix el criteri a les quatre combinacions (GTZAN/FMA × MFCC/mel). k=2000 no millora i costa el doble.
* Fins i tot amb k=1000 el rànquing no és perfecte (Spearman ≈ 0.83): per això a l'etapa 2 hi passen les 5 millors i no només la primera.

Etapes 1 i 2 amb el protocol nou (GTZAN; `W3/BlocA/results/sweep/<feature>/`, gràfics definitius `W3/results_definitius/01–04`):

| | Accuracy a validation (± EE 3.7 pts) | Notes |
| ------ | ------ | ------ |
| Millor finestra, etapa 1 (k=1000) · MFCC / mel | 256/25%: 0.720 / 256/75%: 0.727 | MFCC: 12/12 finestres indistingibles; 1024/25% (0.707) passa a l'etapa 2 |
| Millors paràmetres SIFT, etapa 1 (k=1000) | step=8, size=8: 0.647 | `size` 32 → 0.47–0.51: efecte real; `step` només canvia el cost |
| Millor k, etapa 2 · MFCC / mel / imatge | 3000: 0.727 / 2000: 0.753 / 1000: 0.647 | Tot dins del soroll a partir de k=500; el màxim és un pic sorollós |
| Corba contínua k (W2+W3, MFCC 1024/25%) | 0.471 (10) → 0.644 (50) → 0.704 (500) → 0.707 (1000) → 0.707 (3000) | W2 i W3 coincideixen a k=200 i 500 |
| Corba contínua n_fft (W3 k=1000 + W2 k=500, MFCC / mel) | pla 128–1024 (0.68–0.71); 4096: 0.675 / 0.623 | la finestra llarga perjudica, sobretot Log-Mel |

**Decision.** S'escombra en dues etapes amb **k=1000 fixa** a l'etapa 1 i **les 5 millors** passen a l'etapa 2. Com que l'òptim de l'etapa 2 queda a la vora (k=3000, n_fft=128–256) però **tot el plateau és dins del soroll**, no s'amplia la graella: s'uneixen les corbes de W2 i W3 (k 10→3000, n_fft 128→4096) i es tria dins de la zona plana pel cost (D14): **n_fft=1024, k=1000**.  
**Owner.** Amal

--------------------------------------------------------------------------------

#### D9 · K-fold en lloc d'una única validació (Setmana 3 · Bloc A)

**Problem.** Amb 150 pistes de validació l'error estàndard era ≈ ±3.7 punts: moltes diferències de W2 eren indistingibles del soroll, i només una part de les dades servia per avaluar.  
**Hypothesis.** K-fold (5) sobre train+validation avalua cada pista un cop (≈ 850 pistes), redueix el soroll de l'estimació i permet comparar configuracions de forma aparellada. El diccionari K-Means s'ha de reajustar dins de cada fold perquè no hi hagi fuga.  
**Experiment.** La confiança i els classificadors de W3 usen els mateixos 5 folds estratificats sobre train+validation (l'escombrat de paràmetres, en canvi, fa servir una sola validació: D8); el **test és el de W2 i no es toca**. La configuració `k=500, n_fft=512, 50%` era a la graella completa anterior (`results/anterior_graella_completa/`), així que es pot comparar directament amb el 0.718 de W2. Link: [W3/BlocA/src/data.py](W3/BlocA/src/data.py), [W3/BlocA/src/cv.py](W3/BlocA/src/cv.py)  
**Result.** Amb 5-fold la std entre folds és 2–5 pts i les diferències **aparellades** tenen EE d'1–2 pts, cosa que permet veure efectes que una sola validació no veia: MFCC > Log-Mel (+3.8 ± 1.2 pts amb SVM, 4/5 folds) i LogReg/SVM > RF (+6.7 a +7.2 pts, 5/5 folds). El sweep d'una sola validació, en canvi, donava Log-Mel com a millor per un pic sorollós (`W3/results_definitius/05_mfcc_vs_logmel.png`).

| | W2 (una validació) | W3 (K-fold) |
| ------ | ------ | ------ |
| Pistes per avaluar | 150 | ≈ 850 |
| Error estàndard binomial | ≈ ±3.7 pts | ≈ ±1.6 pts (849 pistes) |
| `k=500, n_fft=512, 50%` | 0.718 | 0.675 ± 0.040 (std entre folds; protocol anterior) |

**Decision.** Les decisions entre representacions i classificadors es prenen amb 5-fold aparellat, no amb el màxim del sweep. K-fold no elimina la fuga per artista de GTZAN: el Bloc C mostra que pot inflar l'accuracy (D13).  
**Owner.** Amal

--------------------------------------------------------------------------------

#### D10 · Ajust dels 3 millors classificadors amb validació creuada per hiperparàmetre (Setmana 3 · Bloc A)

**Problem.** A W2 només l'SVM s'havia ajustat (gamma absoluta que mai va explorar per sota de `scale`), i RF i regressió logística tenien hiperparàmetres fixos amb un sobreajust enorme (train ≈ 0.999 vs val ≈ 0.70-0.75). La primera versió de W3 feia un K-fold **imbricat**, que és lent i difícil d'explicar, i els hiperparàmetres triats canviaven molt d'un fold a un altre.  
**Hypothesis.** Més regularització (C petit a la regressió logística, `min_samples_leaf`/`max_features` al RF, gamma més petita a l'SVM) reduirà la diferència train−val i millorarà uns quants punts. Una validació creuada simple (mateixos 5 folds per a cada valor) és suficient per veure-ho comparant **mitjanes** i **estabilitat entre folds**.  
**Experiment.** Sobre la millor configuració de D8, histogrames BoAW calculats una sola vegada per fold (diccionari reajustat dins de cada fold). Per a cada model i cada valor de la graella: s'entrena als 5 folds, es calcula la mitjana, la std, el mínim i el màxim de l'accuracy de validació i l'accuracy de train. Es tria el valor amb la millor mitjana, es marca quins altres valors en són indistingibles (diferència aparellada < 2·EE) i es comparen els tres millors entre ells (aparellat per folds). No hi ha cerca interior: la mitjana del valor triat és lleugerament optimista i el test (W4) en donarà la xifra honesta. Link: [W3/BlocA/experiments/03_classifiers.py](W3/BlocA/experiments/03_classifiers.py)

| Model | Valors provats | Per què |
| ------ | ------ | ------ |
| Regressió logística | C ∈ {0.001, 0.01, 0.1, 1, 10, 100} (6) | C (força de la regularització L2) és l'únic hiperparàmetre rellevant; escala logarítmica perquè l'efecte és multiplicatiu. Inclou el de W2 (C=1). Amb l'imbricat es triaven valors entre 0.01 i 10 segons el fold (superfície plana): es cobreix tot el rang i les dues vores. |
| Random Forest (300 arbres) | `max_features` ∈ {sqrt, 0.1, 0.3} × `min_samples_leaf` ∈ {1, 3, 5} (9) | El nombre d'arbres no s'ajusta (més arbres no empitjora, només costa). `max_features` decideix quantes paraules mira cada divisió (sqrt(1000) ≈ 3% vs 10% vs 30%); `min_samples_leaf` limita la profunditat i és la manera directa de regularitzar. `max_depth` es treu: és redundant amb `min_samples_leaf` (l'imbricat triava `None` a 4/5 folds). Inclou el de W2 (sqrt, 1). |
| SVM-RBF | C ∈ {1, 10, 100} × gamma = f/d amb f ∈ {0.03, 0.1, 0.3, 1} (12) | C = cost dels errors al train; gamma = abast del nucli. Després de l'`StandardScaler`, `gamma='scale'` ≈ 1/d (f=1, el de W2). L'imbricat triava gamma = 0.1/d als 5 folds i C = 10-100: la graella se centra aquí i hi afegeix C=1 (més regularitzat) i f=0.03 (nucli més ample). |

**Result.** Dades a `W3/BlocA/results/classifiers/<feature>/`: `cerca_hiperparametres.csv` (mitjana, std, mín, màx i veredicte de cada valor), `resultats_folds.csv`, `metriques.csv` (millor de cada model), `comparacio_millors.csv`, gràfiques `cerca_<model>.png` (accuracy vs. hiperparàmetre, amb train), `comparacio.png` (millor vs. default W2), `folds.png` (estabilitat entre folds), `analisi.md`. Referència del protocol anterior (imbricat, MFCC): LogReg 0.735 ± 0.034, SVM 0.735 ± 0.021, RF 0.681 ± 0.018.

| Classificador | Millor valor | Accuracy (± std folds) | mín–màx | Train−val | Default W2 | Valors indistingibles del millor |
| ------ | ------ | ------ | ------ | ------ | ------ | ------ |
| Regressió logística | C=0.01 | **0.761 ± 0.030** | 0.729–0.788 | 0.24 | C=1: 0.752 | 5 de 6 (rang 2.8 pts) |
| Random Forest | mf=0.1, msl=1 | 0.689 ± 0.033 | 0.657–0.741 | 0.31 | sqrt, 1: 0.688 | 6 de 9 (rang 2.9 pts) |
| SVM-RBF | C=10, γ=0.3/d | 0.756 ± 0.037 | 0.706–0.794 | 0.24 | C=10, γ=1/d: 0.746 | 5 de 12 (rang **26.6 pts**) |

(MFCC, fft=256, ov=50%, k=3000, 5 folds.) LogReg ≈ SVM (Δ 0.5 ± 0.8 pts); tots dos superen RF (5/5 folds). Log-Mel: SVM 0.718, LogReg 0.707, RF 0.667; SIFT: SVM 0.666, LogReg 0.662, RF 0.629. LogReg i RF són plans perquè amb d ≫ n les classes ja són separables (train 0.999) i el RF es regularitza pel promig d'arbres; l'SVM-RBF depèn de la interacció C × γ i infraajusta amb C=1 i γ petita (`W3/results_definitius/06` i `07`).

**Decision.** **Regressió logística amb C=0.01** (el valor més regularitzat dels equivalents) com a classificador final; empata amb l'SVM-RBF però és més simple, més estable entre folds, més ràpida i amb probabilitats més ben calibrades. L'SVM-RBF (C=10, γ=0.3/d) queda com a alternativa. Cal tornar a ajustar-los amb la configuració final (D14) abans del test.  
**Owner.** Amal

--------------------------------------------------------------------------------

#### D11 · Com reutilitza el Bloc B el processament del Bloc A (Setmana 3 · Bloc B)

**Problem.** L'entrenament no supervisat (Bloc B) ha de treballar amb la mateixa representació que el classificador, sense duplicar codi ni triar una configuració diferent.  
**Hypothesis.** El Bag of Audio Words ja converteix cada cançó en un vector; l'aprenentatge no supervisat (K-Means, aglomeratiu, GMM) pot treballar directament sobre aquests histogrames amb la millor configuració de D8. El diccionari és no supervisat, de manera que es pot ajustar amb frames de train+validation sense etiquetes ni test.  
**Experiment.** `W3/BlocA/src/pipeline.py` exposa `get_bovw_dataset(feature)`: retorna histogrames de totes les pistes, etiquetes (només per avaluar els clústers), els mateixos folds i la configuració usada. Provat amb dades sintètiques. Link: [W3/BlocA/src/pipeline.py](W3/BlocA/src/pipeline.py)  
**Result.** Funciona i s'usa igual des de qualsevol bloc (`sys.path.insert(0, "W3/BlocA")`; exemple a `W3/BlocA/README.md`).  
**Decision.** El Bloc B importa `src.pipeline` d'A en lloc de copiar-lo. Si cal validar el clustering per folds, es reajusta el diccionari dins de cada fold amb `src/cv.py`. El Bloc C tindrà un `src/` propi perquè canvien la càrrega de dades i la partició (per artista).  
**Owner.** Júlia

--------------------------------------------------------------------------------

#### D12 · Representació, mètriques i selecció del nombre de grups en clustering (Setmana 3 · Bloc B)

**Problem.** Els histogrames BoAW tenen alta dimensionalitat (500–2000 paraules), on les distàncies euclidianes perden contrast. A més, cal decidir quins algorismes comparar, com evitar el col·lapse probabilístic del GMM i quin criteri usar per fixar el nombre de grups sense caure en la inflació trivial de la puresa.  
**Hypothesis.** Aplicar la transformació de Hellinger seguida de PCA (30D) millorarà la separabilitat dels clústers. D'altra banda, l'ARI permetrà identificar el nombre òptim de grups al voltant dels 10 gèneres reals, mentre que la Puresa i l'NMI creixeran artificialment fins al límit de la graella ($G=30$).  
**Experiment.** Sobre les 849 pistes de `train + validation` (`mfcc`, `mel`, `img`): (1) comparació de Directe vs. Hellinger vs. Hellinger + PCA 30D (`04_compare_features.py`); (2) escombrat de $G = 5$ a $G = 30$ grups per a K-Means, Aglomeratiu (Ward), Clustering Espectral i GMM (`01_sweep.py`); (3) anàlisi de certesa amb GMM ajustant la covariància de `full` a `diag` (`02_confidence.py`); (4) comparativa a $G=10$ i projecció 2D t-SNE (`03_classifiers.py`). Link: [W3/BlocB/experiments/00_run_all.py](W3/BlocB/experiments/00_run_all.py)  
**Result.** Dades i gràfiques a `W3/BlocB/results/{sweep,confidence,classifiers,compare_features}/`.

| Aspecte avaluat | Evidència observada |
| ------ | ------ |
| Preprocessament (Hellinger + PCA 30D) | Millora la compacitat i l'ARI respecte als histogrames directes a totes tres modalitats. |
| Nombre òptim de grups ($G = 5\text{–}30$) | L'ARI assoleix el màxim a **$G = 10$ (MFCC: 0.2361)** i **$G = 11$ (Log-mel: ~0.2335)**, i cau a `~0.16` a $G = 30$. En canvi, la Puresa puja fins a `~0.55` a $G = 30$ (arribant al 100% trivial a $G = 849$). |
| Comparació d'algorismes | Rendiment convergent globalment, però **K-Means** lidera l'ARI al rang òptim ($G=10\text{–}12$) i manté millor cohesió interna (Silhouette `~0.14–0.16`) que Ward (`~0.125`). |
| Certesa GMM (`full` vs. `diag`) | Amb `full` les probabilitats col·lapsaven a `1.00`; amb `diag` la mitjana és `0.98` (`mel`, $G=11$) i aflora una cua de pistes frontereres (`0.55–0.95`). |

**Decision.** S'adopta **Hellinger + PCA (30D)** com a espai de treball del Bloc B. Es descarta l'*accuracy* no supervisada i s'estableix l'**ARI** (combinat amb l'estabilitat del Silhouette) com a criteri d'aturada al voltant de **$G = 10\text{–}12$ grups**, descartant les particions fragmentades ($G > 20$). Per a l'anàlisi probabilística s'utilitza GMM amb `covariance_type="diag"`.  
**Owner.** Júlia

--------------------------------------------------------------------------------

#### D13 · Split per artista sobre FMA (Setmana 3 · Bloc C)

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

* **Versió actual (mostra de 300 pistes):** 224 artistes; train 210 / val 45 / test 45 (70/15/15 per gènere); 0 artistes compartits. Amb un split aleatori, el 42.2% de val i el 24.4% de test tenen l'artista a train. L'escombrat i els classificadors es fan per a les dues particions i es comparen al test (`W3/BlocC/main.py`).

**Decision.** S'usa aquest split (`W3/BlocC/results/split.json`, llavor 42) com a partició fixa de FMA; el test no es toca fins a l'avaluació final i no es refà amb `--force`. El Bloc C aplica el mateix protocol que el Bloc A (escombrat en dues etapes sense K-fold i validació creuada simple, D8 i D10), per al split per artista i per a l'aleatori: `python W3/BlocC/main.py`. Pendent: executar-lo amb l'àudio FMA i comparar l'accuracy amb un split aleatori per quantificar quant la inflava la fuga per artista.  
**Owner.** Mar

--------------------------------------------------------------------------------

#### D14 · Configuració definitiva: MFCC, n_fft=1024, solapament 25%, k=1000 (W2 + W3)

**Problem.** Entre les millors configuracions de finestra, solapament i k les diferències són dins del soroll (±3.7 pts), i els gràfics de W3 semblaven contradir-se: `01_millor_per_caracteristica` donava Log-Mel com a millor i `comparacio.png` MFCC. A més, cada setmana només havia mirat un tros dels rangs (k 10–500 a W2 i 200–3000 a W3; n_fft 512–4096 a W2 i 128–1024 a W3), i el solapament no tenia justificació.  
**Hypothesis.** (1) Unint els rangs de W2 i W3 amb la mateixa finestra es veurà una corba contínua amb pujada i plateau (k) o pla i baixada (n_fft). (2) La contradicció MFCC/Log-Mel és soroll de selecció (màxim de 25 mesures d'una sola validació) i es resol amb la comparació aparellada de 5 folds. (3) Dins de la zona equivalent, el cost computacional, la parsimònia i l'estabilitat permeten triar sense perdre accuracy.  
**Experiment.** Sense recalcular cap CSV: `W3/results_definitius/genera_grafics.py` llegeix `W2/results/` i `W3/Bloc{A,B,C}/results/` i genera les corbes contínues (01–02), l'efecte del solapament (03), el cost frames-temps (04), la comparació MFCC vs Log-Mel holdout vs 5-fold aparellat (05), default vs ajustat (06), sensibilitat d'hiperparàmetres (07) i matrius de confusió (08). Link: [W3/results_definitius/ANALISI_RESULTATS.md](W3/results_definitius/ANALISI_RESULTATS.md)  
**Result.**

| Pregunta | Evidència |
| ------ | ------ |
| k | MFCC 1024/25%: 0.471 (10) → 0.704 (500) → 0.707–0.713 (500–3000); temps 10 s (500) → 18 s (1000) → 52 s (3000) |
| n_fft | Pla de 128 a 1024 (MFCC 0.684–0.707); 2048: 0.685; 4096: 0.675 (Log-Mel: 0.623) |
| Solapament | W2: 0.624 / 0.624 / 0.627 / 0.625 (MFCC, 0–75%); frames ×1 / ×1.33 / ×2 / ×4 |
| Cost | 1024/25%: 862 frames/pista, 18 s; 256/25% (millor etapa 1, +1.3 pts dins del soroll): 3 446 frames, 23 s; 128/75%: 20 672 frames, 51 s |
| MFCC vs Log-Mel | Sweep: màxim 0.727 vs 0.753, mitjana 0.697 vs 0.702 (empat). 5-fold aparellat: +5.4 ± 2.3 (LogReg), +3.8 ± 1.2 (SVM), +2.2 ± 1.5 (RF) a favor de MFCC |

**Decision.** **MFCC (20), n_fft=1024, solapament=25%, k=1000, regressió logística C=0.01.** MFCC perquè guanya amb 5-fold aparellat i és més compacta (20 vs 40 dimensions, decorrelada per la DCT, menys sobreajust, més barata); 1024 perquè és la finestra més barata de la zona plana i 46 ms és l'escala on la música és quasi estacionària; 25% perquè és el mínim que cobreix les vores de la finestra de Hann amb només ×1.33 frames; k=1000 perquè és dins del plateau a les dues setmanes. L'elecció inicial de Log-Mel es descarta: no té suport a les dades.  
**Owner.** Grup

--------------------------------------------------------------------------------

#### Referències

* Tzanetakis, G. i Cook, P. (2002). *Musical genre classification of audio signals.* IEEE Transactions on Speech and Audio Processing.
* Defferrard, M. et al. (2017). *FMA: A Dataset for Music Analysis.* ISMIR.
* Dataset GTZAN (mirall de Kaggle): [https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification/data](https://www.kaggle.com/datasets/andradaolteanu/gtzan-dataset-music-genre-classification/data)
