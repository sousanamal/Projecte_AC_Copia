# W3 · Bloc C — Split per artista vs split aleatori (FMA, dataset reduït de 300 pistes)

Tots els scripts s'executen **des de l'arrel del repositori**. Punt d'entrada únic: `W3/BlocC/main.py`.

## Problema

Si cançons del mateix artista són a train i a validation/test, el model pot reconèixer **l'artista** (producció,
veu, mastering…) i no el gènere, i l'accuracy surt inflada. GTZAN no té metadades d'artista; el subconjunt FMA sí
(`fma_subset_metadata.csv`). Aquí es comparen dues particions de les mateixes pistes:

* **artist**: es reparteixen **artistes** (no pistes) entre train / validation / test (70 / 15 / 15); cap artista és a dos conjunts.
* **random**: partició aleatòria estratificada per gènere (70 / 15 / 15); un mateix artista pot ser a train i a test.

Tot l'entrenament (escombrat de paràmetres i classificadors) es fa **dues vegades, una amb cada partició**, i al final
es compara la millor combinació de cada una al test.

## Dades

| | |
|---|---|
| Àudio | `data/fma_subset/<genere>/<track_id>.mp3` (`descarregar_dades/download_fma_subset.py`; no es puja a GitHub) |
| Metadades | `fma_subset_metadata.csv` (es busca a `data/fma_subset/` i a l'arrel) |
| Mostra | **300 pistes** equilibrades (100 de `hiphop`, `pop`, `rock`), fixades a `results/comparacio/sample_300.csv` |
| Split per artista | `results/split.json`: train 210 / val 45 / test 45 pistes (70/70/70 · 15/15/15 per gènere), 224 artistes, 0 compartits |
| Fuga amb split aleatori | 42.2% de les pistes de val i 24.4% de les de test tenen l'artista a train (`results/split/analisi.md`) |

## Pipeline

```text
main.py
 ├── 01_split_per_artista.py  -> results/split.json i results/split/ (informe del split)
 ├── 02_sweep_i_models.py     -> per a CADA partició (artist i random):
 │     1. ESCOMBRAT SENSE K-FOLD (train -> validation)            results/sweep/<partició>/<feature>/
 │          etapa 1: k FIXA = 1000, totes les finestres n_fft {128,256,512,1024} × solapament {25,50,75}%
 │          etapa 2: les 5 millors finestres × k {200, 500, 1000, 2000, 3000}
 │     2. CLASSIFICADORS AMB VALIDACIÓ CREUADA SIMPLE (sense imbricat)   results/classifiers/<partició>/<feature>/
 │          5 folds sobre train+val (artist: agrupats per artista; random: estratificats)
 │          per a cada valor de la graella: entrenar als 5 folds, guardar mètriques, fer la mitjana
 │          comparar mitjanes i estabilitat entre folds dels millors
 ├── 03_comparacio_splits.py  -> per a cada partició: configuració i hiperparàmetres calibrats amb ELLA MATEIXA,
 │                               millor (característica × classificador) per validation i resultats train/val/test
 └── 04_informe_i_checks.py   -> comprovacions de fuga + results/comparacio/informe.md + figures/
```

### Escombrat (sense K-fold)

* Cada configuració: K-Means i Random Forest (200 arbres) entrenats amb el **train** de la partició i accuracy a
  **validation** (45 pistes). El test no es toca. Soroll: error estàndard binomial ≈ ±7 punts amb 45 pistes, per això
  passen **5** finestres a l'etapa 2 i no només una.
* **k fixa = 1000** a l'etapa 1 (`K_FIX` a `src/config.py`). Justificació: `results/sweep/justificacio_k_fixa.md`
  (amb l'escombrat complet anterior de FMA, k=1000 deixa la millor finestra real dins del top 5 amb ≈ 0.4 punts de pèrdua;
  aquí n'hi hauria prou amb 500, però es manté 1000 com al Bloc A, on k=500 deixava la millor finestra MFCC en última posició).
* La k es busca després **per a les dues característiques alhora**, cadascuna amb les seves millors finestres
  (`results/sweep/<partició>/k_caracteristiques.png`).
* Sortides per característica: `etapa1_*.csv/_ranking.csv/_analisi.md`, `e1_01_heatmap`, `e1_02_linies`,
  `e1_03_frames_temps`, `e1_04_ranking`, `etapa2_*`, `e2_01_k_per_config`, `e2_02_heatmap_config_k`, `e2_03_temps_k`.

### Classificadors (validació creuada simple)

| Model | Valors provats | Per què |
|---|---|---|
| Regressió logística | C ∈ {0.001, 0.01, 0.1, 1, 10, 100} | C (regularització L2) és l'únic hiperparàmetre rellevant; escala log; inclou el per defecte (1) i les dues vores |
| Random Forest (300 arbres) | max_features ∈ {sqrt, 0.1, 0.3} × min_samples_leaf ∈ {1, 3, 5} | quantes paraules mira cada divisió i mida mínima de fulla (regularització directa); max_depth fora (redundant) |
| SVM-RBF | C ∈ {1, 10, 100} × gamma = f/d, f ∈ {0.03, 0.1, 0.3, 1} | gamma relativa a d = k (f=1 ≈ `scale`, el per defecte); valors més petits = nucli més suau |

Sortides: `resultats_folds.csv` (cada valor i cada fold), `cerca_hiperparametres.csv` (mitjana, std, mín, màx, train,
veredicte vs. el millor), `metriques.csv` (millor de cada model), `comparacio_millors.csv` (millors entre ells, aparellat
per folds), `best_hyperparams.json`, `cerca_<model>.png`, `folds.png`, matrius de confusió out-of-fold, `analisi.md`.

## Com s'executa

```bash
pip install -r requirements.txt
python descarregar_dades/download_fma_subset.py          # àudio -> data/fma_subset (si no el teniu)
python W3/BlocC/main.py                                  # tot: split + sweep i models (artist i random) + comparació + informe
python W3/BlocC/main.py --quick                          # prova ràpida (graelles petites)
python W3/BlocC/main.py --pas sweep                      # només 02
python W3/BlocC/experiments/02_sweep_i_models.py --strategies artist --features mfcc
python W3/BlocC/experiments/02_sweep_i_models.py --skip-sweep     # només classificadors, amb l'escombrat existent
python W3/BlocC/experiments/02_sweep_i_models.py --plots-only     # refà les gràfiques de l'escombrat
```

## Estructura

```text
W3/BlocC/
├── main.py
├── src/
│   ├── config.py        <- rutes, mostra de 300, 70/15/15, K_FIX, TOP_N, graelles de l'escombrat, STRATEGIES
│   ├── metadata.py, cleaning.py, split.py   <- metadades, mostra equilibrada, split per artista
│   ├── data.py          <- make_split / make_folds / random_split_indices + strategy_split, holdout, strategy_folds
│   ├── features.py, boaw.py, cv.py          <- MFCC/log-mel, K-Means + histogrames, histogrames per fold
│   ├── sweep.py         <- escombrat en dues etapes sense K-fold
│   ├── sweep_plots.py   <- gràfiques i anàlisi de l'escombrat (mateix codi que el Bloc A)
│   ├── models.py        <- classificadors i graelles de la validació creuada simple
│   ├── pipeline.py      <- best_config(feature, estratègia), resolve_config, get_bovw_dataset
│   └── evaluation.py, plots.py
├── experiments/  01_split_per_artista.py · 02_sweep_i_models.py · 03_comparacio_splits.py · 04_informe_i_checks.py
└── results/
    ├── split.json, split/                  <- partició per artista
    ├── sweep/<artist|random>/<feature>/    <- escombrat (es genera amb 02)
    ├── classifiers/<artist|random>/<feature>/
    ├── comparacio/                         <- sample_300.csv, millor combinació de cada partició, informe.md, figures/
    └── anterior_graella_completa/          <- resultats del protocol anterior (graella completa amb K-fold + imbricat)
```

## Limitacions

* 300 pistes: validation i test són de 45 pistes (±7 punts d'error estàndard). Les diferències petites no es poden distingir.
* L'agrupament és pel **nom** d'artista: col·laboracions i àlies poden deixar una fuga residual.
* Només 3 gèneres (atzar 33%): no comparable numèricament amb els 10 gèneres de GTZAN.

## Estat

Codi provat de punta a punta amb **àudio sintètic** (MP3 amb els noms de `sample_300.csv`): `main.py --quick` acaba sense
errors i genera escombrat, classificadors, comparació i informe per a les dues particions. **Pendent:** executar
`python W3/BlocC/main.py` amb l'àudio real de FMA. Els resultats de `results/comparacio/millors_*.csv` i les figures
actuals són de l'execució anterior (protocol antic) fins que es torni a executar.
