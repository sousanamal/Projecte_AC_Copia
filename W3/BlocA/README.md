# W3 · Bloc A — Refinament del classificador (mateixos experiments que W2, amb canvis)

Tots els scripts s'executen **des de l'arrel del repositori**. L'estructura és la mateixa que a W2
(`src/`, `experiments/`, `results/<experiment>/<característica>/`): s'han mantingut els mateixos experiments
(escombrat, confiança, classificadors, comparació) i només s'ha canviat el que demanava la guia.

## Què ha canviat respecte a W2

| Punt de la guia | Canvi | On |
|---|---|---|
| **1. Imatge** | `img` ja no llegeix l'espectrograma per **columnes**: es busquen **patrons 2D** amb descriptors **SIFT** i el mateix BoAW (K-Means entrenat amb els descriptors del train → histograma). Només varia `k` | `src/features.py` (`sift_descriptors`), `config.py` (`SIFT_MODE` i paràmetres) |
| **2. Finestra / k** | Graella **reduïda** i desplaçada cap on W2 tenia l'òptim a la vora: k ∈ {200, 500, 1000, 2000}, n_fft ∈ {256, 512, 1024}, solapament ∈ {50, 75}%. Es treuen els valors descartats (n_fft 2048-4096, solapament 0 i 25%, k ≤ 100). Afegit un control de hop | `experiments/01_sweep.py` |
| **3. K-fold** | K-fold estratificat (5) sobre train+validation; **el test és el mateix de W2** i no es toca. El diccionari K-Means es reajusta **dins de cada fold** (sense fuga) | `src/data.py`, `src/cv.py` |
| **4. Classificadors** | Regressió logística, Random Forest i SVM-RBF amb hiperparàmetres ajustats (K-fold imbricat). kNN i Naive Bayes descartats | `experiments/03_classifiers.py` |

## Estructura

```text
W3/BlocA/
├── src/                      <- codi reutilitzable (també per al Bloc B)
│   ├── config.py             <- rutes i constants (SIFT, K-fold...)
│   ├── cleaning.py           <- neteja automàtica (igual que W2)
│   ├── features.py           <- MFCC, log-mel i imatge (SIFT)
│   ├── data.py               <- test fix + K-fold sobre train+val
│   ├── boaw.py               <- diccionari K-Means + histogrames BoAW
│   ├── cv.py                 <- BoAW dins de cada fold
│   ├── evaluation.py         <- top-k i matriu de confusió
│   └── pipeline.py           <- get_bovw_dataset(): entrada per al Bloc B
├── experiments/
│   ├── 00_run_all.py         <- executa tot (mfcc, mel, img) i la comparació
│   ├── 01_sweep.py           <- D7/D8: k, finestra, solapament (K-fold)
│   ├── 02_confidence.py      <- confiança, top-k, fiabilitat (prediccions out-of-fold)
│   ├── 03_classifiers.py     <- D10: LogReg, RF, SVM ajustats (K-fold imbricat)
│   ├── 04_compare_features.py<- MFCC vs log-mel vs imatge-SIFT
│   ├── inspect_image.py      <- ajuda: veure la imatge i la graella SIFT (marges/eixos?)
│   └── _common.py, sweep_plots.py
└── results/                  <- un apartat per experiment, i dins una carpeta per característica
    ├── sweep/<feature>/      <- 01: CSV, ranking, anàlisi, gràfiques
    ├── confidence/<feature>/ <- 02
    ├── classifiers/<feature>/<- 03 (mètriques, matrius de confusió, hiperparàmetres)
    └── comparison/           <- 04
```

## Com s'executa

```bash
pip install -r requirements.txt                    # inclou opencv-python (SIFT)
python W3/BlocA/experiments/00_run_all.py --quick  # prova ràpida
python W3/BlocA/experiments/00_run_all.py          # complet (l'escombrat és la part lenta)

# O pas a pas, per a cada característica (--feature mfcc | mel | img):
python W3/BlocA/experiments/01_sweep.py --feature mfcc
python W3/BlocA/experiments/02_confidence.py --feature mfcc     # usa la millor configuració de l'escombrat
python W3/BlocA/experiments/03_classifiers.py --feature mfcc
python W3/BlocA/experiments/04_compare_features.py
python W3/BlocA/experiments/01_sweep.py --feature mfcc --plots-only   # refà gràfiques sense recalcular
python W3/BlocA/experiments/inspect_image.py                    # comprova marges de les imatges
```

* L'escombrat es desa progressivament i **es reprèn** si s'interromp.
* Amb finestres curtes i solapament 75% (n_fft=256) hi ha unes 10.000 frames per pista: és el que més triga i més memòria usa. Es pot reduir amb `--n_ffts`, `--ks`, `--overlaps`. Les característiques es desen a `W3/BlocA/cache/` (no es puja).
* `--features mfcc img` a `00_run_all.py` omet log-mel (empatava amb MFCC a W2) per estalviar temps.

## Detalls de disseny que cal conèixer

* **Per què el diccionari es reajusta a cada fold.** El K-Means és «aprendre» dels frames. Si s'ajustés amb tot train+val abans de partir, el fold de validació ja hauria influït el vocabulari (fuga d'informació).
* **K-fold imbricat a 03.** Triar el millor de la graella i informar d'aquell mateix valor és optimista. Amb una cerca interior de 3 folds dins de cada fold exterior, l'accuracy «ajustat» es mesura en pistes que la cerca no ha vist. L'ajust final amb tot train+val (`best_hyperparams.json`) només serveix per **triar**.
* **Graella de gamma de l'SVM.** A W2 era absoluta (0.01…1) i amb k=500 `gamma='scale'` ≈ 0.002 era més petit que tots els valors: mai es va explorar per sota. Ara gamma = f/d (d = k).
* **Control de hop.** A W2, n_fft i solapament canviaven alhora el nombre de frames. 256/50% i 512/75% (hop 128) i 512/50% i 1024/75% (hop 256) tenen el mateix nombre de frames: `analisi.md` els compara.
* **n_mels.** Amb n_fft=256 només hi ha 129 bins: s'usen 64 bandes mel (128 a 512 i 1024). És un canvi de preprocessament.
* **SIFT: punts fixos o punts d'interès (un sol codi, un interruptor).** A `src/config.py`, `SIFT_MODE = "dens"` posa els punts en una graella fixa (`SIFT_STEP`, `SIFT_SIZE`); `SIFT_MODE = "detectat"` deixa que SIFT detecti els punts d'interès (`SIFT_NFEATURES`, `SIFT_CONTRAST`, `SIFT_EDGE`, `SIFT_SIGMA`). Cada mode només fa servir els seus paràmetres (està comentat a `config.py`). La memòria cau inclou mode i paràmetres, així que canviar-ne un recalcula els descriptors. Per comparar els dos modes: executa `01_sweep.py --feature img` amb un mode, reanomena `results/sweep/img` (p. ex. `img_dens`), canvia el mode i torna a executar. `inspect_image.py` dibuixa els punts del mode actiu.
* **Imatge: marges.** Mireu `inspect_image.py`; si hi ha marges/eixos, ajusteu `IMAGE_CROP` a `src/config.py`. Els descriptors SIFT es calculen a grisos (es perd el color del mapa de colors). Els descriptors passen per un `StandardScaler` abans del K-Means (mateix codi que l'àudio); no s'ha comparat sense escalar.
* **K-fold no elimina la fuga per artista** de GTZAN. Això només ho mesura el Bloc C.

## Per al Bloc B (entrenament no supervisat)

L'aprenentatge no supervisat treballa sobre els mateixos vectors BoAW. Així la companya reutilitza el processament sense duplicar codi:

```python
import sys; sys.path.insert(0, "W3/BlocA")
from src.pipeline import get_bovw_dataset

D = get_bovw_dataset("mfcc")                       # amb la millor configuració de l'escombrat
X = D["H"][D["idx_trainval"]]                      # histogrames BoAW (train+validation)
y = D["y"][D["idx_trainval"]]                      # etiquetes: NOMÉS per avaluar els clústers, no per ajustar-los
# D["folds"]: els mateixos K folds de A; D["genres"], D["files"], D["cfg"]
```

El diccionari d'aquesta funció s'ajusta amb frames de train+validation **sense etiquetes ni test**, perquè K-Means és no supervisat.
Si el clustering s'ha de validar per folds, es pot reajustar el diccionari dins de cada fold amb `src/cv.fold_histograms`.

## Estat

El codi s'ha provat de punta a punta amb dades **sintètiques** només per comprovar que funciona. **Els resultats reals s'han d'executar amb GTZAN**: per això a D7–D10 del README principal els camps *Result* i *Decision* estan per completar.
