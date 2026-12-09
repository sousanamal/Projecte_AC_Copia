# W3 · Bloc C — Split per artista (subconjunt FMA)

Tots els scripts s'executen **des de l'arrel del repositori**. L'estructura és la del Bloc A
(`src/`, `experiments/`, `results/`) i les dades queden en **el mateix format que les d'entrada del Bloc A**, de manera
que el pipeline (BoAW, K-fold, classificadors) es pot reutilitzar sense canvis.

## Problema

Si cançons del mateix artista són a train i a validation/test, el model pot reconèixer **l'artista** (producció,
veu, mastering…) i no el gènere, i l'accuracy surt inflada. GTZAN no té metadades d'artista; el subconjunt FMA sí
(`fma_subset_metadata.csv`). Aquí es reparteixen els **artistes** (no les pistes) entre train, validation i test.

## Dades

| | |
|---|---|
| Àudio | `data/fma_subset/<genere>/<track_id>.mp3` (`descarregar_dades/download_fma_subset.py`; no es puja a GitHub) |
| Metadades | `fma_subset_metadata.csv`: `track_id, genre_fma, genre, artist, title, license, path` (es busca primer a `data/fma_subset/` i després a l'arrel) |
| Contingut | 3000 clips de 30 s: 1000 de cadascun dels gèneres `hiphop`, `pop`, `rock` · 932 artistes (491 amb una sola pista, màxim 68; 7 artistes amb pistes a dos gèneres) |

## Format de sortida (compatible amb el Bloc A)

| Bloc A | Bloc C |
|---|---|
| `get_valid_files()` → `(files, labels, genres)`, `files` = `'genere/nom.wav'` | **igual**: `files` = `'hiphop/000002.mp3'` (la columna `path` del CSV), `labels` = enters, `genres` = `['hiphop','pop','rock']` |
| `results/split.json` = `{"train": [...], "val": [...], "test": [...]}` amb noms de fitxer (format de W2) | **igual**, a `W3/BlocC/results/split.json` |
| `get_data(feature, n_fft, overlap)` → `(tracks, y, genres, folds)` | **igual**; els `folds` són `[(idx_train, idx_val), ...]` |
| `get_bovw_dataset(feature)` → `H, y, genres, files, folds, idx_trainval, idx_test, cfg, model` | **igual** + `artists`, `idx_train`, `idx_val` |

Diferències de neteja (necessàries per ser MP3 de FMA): no s'exigeix mono ni 22 050 Hz (`librosa` remostreja i fa mono);
es descarta el que és il·legible, fora de 25–35 s, silenciós, constant o amb NaN/Inf.

## Com es fa el split

1. **Unitat = artista** (nom normalitzat: NFKC, minúscules, espais col·lapsats). Tots els temes d'un artista van al mateix conjunt.
2. **Objectiu = 70 / 15 / 15 de pistes** (com al Bloc A) i la **mateixa proporció de gèneres** a cada conjunt.
3. Com que els artistes tenen mides molt diferents (1–68 pistes) es resol com un petit problema d'assignació: greedy
   aleatoritzat (artistes grans primer, els d'una pista omplen els forats) + cerca local, 300 reinicis, es queda el de menor
   cost (khi-quadrat entre pistes i objectiu per conjunt × gènere). Determinista per a una llavor (`SEED=42`).
4. **K-fold (5) sobre train+validation** amb `StratifiedGroupKFold` (estratificat per gènere i **agrupat per artista**):
   els folds tampoc no comparteixen artistes. El diccionari K-Means es reajusta dins de cada fold, com al Bloc A.
5. Comprovacions dures (asserció): cap artista a dos conjunts, cap artista compartit entre train i validation de cap fold,
   el test no entra als folds. `make_split` ho torna a comprovar cada cop que llegeix `split.json`.

### Resultat (3000 pistes, llavor 42)

| Conjunt | Pistes | % | Artistes | hiphop / pop / rock |
|---|---|---|---|---|
| train | 2100 | 70.0% | 652 | 700 / 700 / 700 |
| val | 450 | 15.0% | 139 | 150 / 150 / 150 |
| test | 450 | 15.0% | 141 | 150 / 150 / 150 |

* Fuga per artista: **0** artistes compartits. Amb un split **aleatori** per pistes (mateixes fraccions), el **80.9%** de les pistes de validation i el **78.9%** de les de test tindrien l'artista a train.
* Aquestes xifres s'han calculat **només amb les metadades** (`--no-audio-check`). Si en executar amb l'àudio la neteja descarta algun clip, torneu a executar l'script: el split és determinista i només canvia el que calgui.
* Detall: `results/split/analisi.md`, `resum_conjunts.csv`, `resum_folds.csv`, `split_artistes.csv` (pista → artista → conjunt) i les gràfiques `01_*.png`, `02_*.png`.

## Estructura

```text
W3/BlocC/
├── src/                      <- mateixa API que BlocA/src
│   ├── config.py             <- rutes FMA, fraccions 70/15/15, SEED, K-fold
│   ├── metadata.py           <- llegeix fma_subset_metadata.csv, normalitza l'artista
│   ├── cleaning.py           <- get_valid_files() -> (files, labels, genres) (MP3)
│   ├── split.py              <- group_split(): reparteix artistes 70/15/15 + check_no_leak()
│   ├── data.py               <- make_split / trainval_index / make_folds (agrupat) / get_data / get_artists
│   ├── features.py           <- MFCC i log-mel (igual que A; sense imatge/SIFT)
│   ├── boaw.py, cv.py, evaluation.py   <- idèntics als de A
│   └── pipeline.py           <- get_bovw_dataset(): igual que A, + artists
├── experiments/
│   ├── 01_split_per_artista.py   <- crea results/split.json i l'informe (aquest bloc)
│   └── _common.py                <- igual que A (FEATURES = mfcc, mel)
└── results/
    ├── split.json            <- partició train/val/test per artista (format W2/A)
    └── split/                <- informe, taules i gràfiques del split
```

## Com s'executa

```bash
pip install -r requirements.txt
python descarregar_dades/download_fma_subset.py                    # àudio -> data/fma_subset (si no el teniu)
python W3/BlocC/experiments/01_split_per_artista.py                # neteja + split + informe
python W3/BlocC/experiments/01_split_per_artista.py --no-audio-check   # només metadades (prova sense àudio)
python W3/BlocC/experiments/01_split_per_artista.py --force        # refà el split (canvia el test!)
python W3/BlocC/experiments/01_split_per_artista.py --revalidate   # torna a validar tot l'àudio
```

**No refeu el split (`--force`) un cop hàgiu mirat el test**: `results/split.json` és el que fixa el test per sempre
(igual que `W2/results/split.json` al Bloc A).

## Reutilitzar els experiments del Bloc A sobre FMA

`src/` de C té la mateixa API que el d'A i `experiments/_common.py` és el d'A, així que els scripts d'A funcionen
copiats a `W3/BlocC/experiments/` sense tocar-los (s'ha comprovat amb dades sintètiques):

```bash
cp W3/BlocA/experiments/0[0-4]_*.py W3/BlocA/experiments/sweep_plots.py W3/BlocC/experiments/   # no sobreescriu 01_split_per_artista.py
python W3/BlocC/experiments/01_sweep.py --feature mfcc
python W3/BlocC/experiments/02_confidence.py --feature mfcc
python W3/BlocC/experiments/03_classifiers.py --feature mfcc
python W3/BlocC/experiments/00_run_all.py --features mfcc mel      # tot (sense imatge: FMA no en té)
```

Cal tenir en compte (cosmètic, no afecta els càlculs): només hi ha 3 classes, així que l'atzar és 33%, no 10%; les
línies d'atzar de les gràfiques i el «top-3» (= 100%) d'`02_confidence.py` s'han de llegir amb això present.
La característica `img` no existeix a C.

## Limitacions

* L'agrupament és pel **nom** d'artista: col·laboracions («A & B») i àlies d'una mateixa persona compten com a artistes diferents i poden deixar una fuga residual.
* Només 3 gèneres (hiphop, pop, rock): els resultats no són comparables numèricament amb els 10 gèneres de GTZAN (atzar 33% vs 10%).
* Els artistes molt grans (fins a 68 pistes) no es poden dividir; la proporció de gèneres és exacta gràcies als molts artistes petits.
* Segueix havent-hi altres fonts de fuga possibles (àlbum, mateixa sessió d'enregistrament) que les metadades no recullen.

## Estat

Split, neteja i adaptació de les dades: **fets i provats** (split amb les metadades reals; pipeline complet amb àudio sintètic).
Pendent: executar amb l'àudio real de FMA i córrer el pipeline d'A per mesurar quant baixa l'accuracy respecte a un split aleatori.
