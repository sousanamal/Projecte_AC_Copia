# W3 · Bloc A — Refinament del classificador (mateixos experiments que W2, amb canvis)

Tots els scripts s'executen **des de l'arrel del repositori**. L'estructura és la mateixa que a W2
(`src/`, `experiments/`, `results/<experiment>/<característica>/`): s'han mantingut els mateixos experiments
(escombrat, confiança, classificadors, comparació) i només s'ha canviat el que demanava la guia.

## Què ha canviat respecte a W2

| Punt de la guia | Canvi | On |
|---|---|---|
| **1. Imatge** | `img` ja no llegeix l'espectrograma per **columnes**: es busquen **patrons 2D** amb descriptors **SIFT** i el mateix BoAW (K-Means entrenat amb els descriptors del train → histograma). Només varia `k` | `src/features.py` (`sift_descriptors`), `config.py` (`SIFT_MODE` i paràmetres) |
| **2. Finestra / k** | **Escombrat en dues etapes i sense K-fold** (una sola partició train → validation; més ràpid que la graella completa k × finestra amb K-fold): (1) **k fixa = 1000** i es proven totes les finestres n_fft ∈ {128, 256, 512, 1024} × solapament ∈ {25, 50, 75}% — o, per a la imatge, els paràmetres del **SIFT dens** step ∈ {8, 12, 16} × size ∈ {8, 16, 24, 32}; (2) amb les **5 millors** es busca k ∈ {200, 500, 1000, 2000, 3000}, igual per a les tres característiques. La k fixa es justifica amb dades (`justifica_k_fixa.py`) | `experiments/01_sweep.py`, `justifica_k_fixa.py`, `sweep_plots.py` |
| **3. K-fold** | K-fold estratificat (5) sobre train+validation **només per als classificadors i la confiança** (l'escombrat de paràmetres no en fa); **el test és el mateix de W2** i no es toca. El diccionari K-Means es reajusta **dins de cada fold** (sense fuga) | `src/data.py`, `src/cv.py` |
| **4. Classificadors** | Regressió logística, Random Forest i SVM-RBF amb **validació creuada simple per hiperparàmetre** (sense imbricat): cada valor de la graella s'entrena als mateixos 5 folds, se'n fa la mitjana i es comparen mitjanes i estabilitat entre folds. kNN i Naive Bayes descartats | `experiments/03_classifiers.py` |

## Estructura

```text
W3/BlocA/
├── src/                      <- codi reutilitzable (també per al Bloc B)
│   ├── config.py             <- rutes i constants (SIFT, K-fold, K_FIX, TOP_N...)
│   ├── cleaning.py           <- neteja automàtica (igual que W2)
│   ├── features.py           <- MFCC, log-mel i imatge (SIFT)
│   ├── data.py               <- test fix + K-fold sobre train+val
│   ├── boaw.py               <- diccionari K-Means + histogrames BoAW
│   ├── cv.py                 <- BoAW dins de cada fold
│   ├── evaluation.py         <- top-k i matriu de confusió
│   └── pipeline.py           <- get_bovw_dataset(): entrada per al Bloc B
├── experiments/
│   ├── 00_run_all.py         <- executa tot (mfcc, mel, img) i la comparació
│   ├── 01_sweep.py           <- D7/D8: escombrat en 2 etapes (k fixa -> finestra / SIFT dens; després k)
│   ├── justifica_k_fixa.py   <- D8: per què k=1000 a l'etapa 1 (amb la graella completa anterior)
│   ├── 02_confidence.py      <- confiança, top-k, fiabilitat (prediccions out-of-fold)
│   ├── 03_classifiers.py     <- D10: LogReg, RF, SVM amb validació creuada per hiperparàmetre
│   ├── 04_compare_features.py<- MFCC vs log-mel vs imatge-SIFT
│   ├── inspect_image.py      <- ajuda: veure la imatge i la graella SIFT (marges/eixos?)
│   └── _common.py, sweep_plots.py
└── results/                  <- un apartat per experiment, i dins una carpeta per característica
    ├── sweep/                <- justificacio_k_fixa.md/.csv/.png · k_tres_caracteristiques.png/.md
    │   └── <feature>/        <- 01: etapa1_*.csv/md, e1_*.png · etapa2_*.csv/md, e2_*.png
    ├── confidence/<feature>/ <- 02
    ├── classifiers/<feature>/<- 03 (cerca per valor, millors, estabilitat entre folds, matrius de confusió)
    ├── comparison/           <- 04
    └── anterior_graella_completa/ <- resultats GTZAN del protocol anterior (graella completa + imbricat): base de la justificació de k
```

## Com s'executa

```bash
pip install -r requirements.txt                    # inclou opencv-python (SIFT)
python W3/BlocA/experiments/00_run_all.py --quick         # prova ràpida (graelles petites, 3 folds)
python W3/BlocA/experiments/00_run_all.py                 # complet: etapa 1 i 2 + 02 + 03 + 04
python W3/BlocA/experiments/00_run_all.py --sweep etapa1  # només l'etapa 1 de les tres característiques (per mirar-la abans)

# O pas a pas:
python W3/BlocA/experiments/justifica_k_fixa.py                       # per què k=1000 (no recalcula res)
python W3/BlocA/experiments/01_sweep.py --feature mfcc --etapa 1      # finestres amb k fixa
python W3/BlocA/experiments/01_sweep.py --feature img --etapa 1       # paràmetres del SIFT dens amb k fixa
python W3/BlocA/experiments/01_sweep.py --feature mfcc mel img --etapa 2   # k sobre les 5 millors de cadascuna + gràfica conjunta
python W3/BlocA/experiments/02_confidence.py --feature mfcc           # usa la millor configuració de l'escombrat
python W3/BlocA/experiments/03_classifiers.py --feature mfcc          # validació creuada per hiperparàmetre
python W3/BlocA/experiments/04_compare_features.py
python W3/BlocA/experiments/01_sweep.py --feature mfcc mel img --plots-only   # refà gràfiques sense recalcular
python W3/BlocA/experiments/inspect_image.py                          # comprova marges i punts SIFT
```

* Opcions de l'escombrat: `--k-fix` (k de l'etapa 1), `--top` (quantes passen a l'etapa 2), `--n_ffts`, `--overlaps`, `--steps`, `--sizes`, `--ks`. Per defecte surten de `src/config.py` (`K_FIX`, `TOP_N`) i `experiments/_common.py` (graelles).
* Els CSV es desen progressivament i **es reprenen** si s'interromp. Les files de l'etapa 1 amb k = K_FIX es reutilitzen a l'etapa 2 (no es recalculen).
* n_fft=128 amb solapament 75% dona ≈ 20.000 frames per pista: és la configuració que més triga i més memòria usa (es pot treure amb `--n_ffts 256 512 1024`). Amb SIFT, step=8 dona ≈ 1.900 descriptors per imatge. Les característiques es desen a `W3/BlocA/cache/` (no es puja).

## Escombrat en dues etapes (D8)

```text
ETAPA 1 · k = 1000 fixa                                  ETAPA 2 · k
  mfcc, mel : n_fft {128,256,512,1024} × solap. {25,50,75}%    les 5 millors de l'etapa 1
  img       : SIFT dens step {8,12,16} × size {8,16,24,32}      × k {200, 500, 1000, 2000, 3000}
  -> rànquing (mitjana K-fold), top 5                           -> millor (configuració, k) = la que fan servir 02, 03 i el Bloc B
```

* **Per què k fixa = 1000 i no 50 o 500.** `justifica_k_fixa.py` ho calcula amb la graella completa anterior (dades reals): k ≤ 200 perd 2-5 punts; k=500 deixava la millor finestra MFCC en **última** posició (l'etapa 2 no l'hauria recuperada); k=1000 és la més barata que la deixa al top 5 a GTZAN i a FMA, amb ≈ 0.5 punts de pèrdua mitjana; k=2000 no millora i costa el doble. Detall: `results/sweep/justificacio_k_fixa.md`.
* **Per què 5 i no només la millor.** Les diferències entre finestres amb k fixa són d'1-2 punts (dins del soroll) i el rànquing canvia una mica amb k (Spearman ≈ 0.8): passar-ne 5 evita triar una finestra «per sort».
* **Sense K-fold.** La calibració de paràmetres (finestra, SIFT, k) es fa amb **una sola partició train → validation** (`split.json`: la de W2, 150 pistes de validation; el test no es toca). El diccionari i el Random Forest s'entrenen amb el train i es mesura l'accuracy a validation. El K-fold queda per als classificadors (03) i la confiança (02).
* **Què es mesura.** Per a cada configuració: accuracy a validation amb el seu **error estàndard binomial** (≈ ±3.7 punts amb 150 pistes), macro F1, accuracy de train, frames (o descriptors) per pista, segons, i diferència amb la millor (veredicte «indistingible» si |Δ| < 2·EE(Δ)). L'`etapa1_analisi.md` resumeix l'efecte de cada paràmetre i el control de hop; l'`etapa2_analisi.md`, quant aporta k i quin és el k més petit indistingible del millor.
* **Gràfiques.** Etapa 1: `e1_01_heatmap` (finestra × solapament o step × size), `e1_02_linies` (efecte de cada paràmetre), `e1_03_frames_temps` (accuracy i cost vs. frames), `e1_04_ranking` (top 5 i veredicte). Etapa 2: `e2_01_k_per_config`, `e2_02_heatmap_config_k`, `e2_03_temps_k`. Les barres d'error són l'EE binomial. Conjunta: `results/sweep/k_tres_caracteristiques.png`.
* **Limitació.** Amb 150 pistes de validation, diferències de menys de ~7 punts són dins del soroll: per això passen 5 configuracions a l'etapa 2 i no només una. No es proven totes les combinacions: una finestra descartada a l'etapa 1 podria haver anat millor amb una altra k. La justificació de la k fixa mesura aquest risc amb les dades anteriors.

## Classificadors: validació creuada per hiperparàmetre (D10)

Sense K-fold imbricat. Els histogrames BoAW de cada fold es calculen **una vegada**; després, per a cada model i cada valor de la graella, s'entrena als 5 folds amb aquell valor i se'n fa la mitjana. Tots els valors fan servir els mateixos folds (comparacions aparellades).

| Model | Valors provats | Per què |
|---|---|---|
| Regressió logística | C ∈ {0.001, 0.01, 0.1, 1, 10, 100} | C és l'únic hiperparàmetre rellevant (regularització L2); escala log; inclou el de W2 (C=1) i les dues vores. L'imbricat anterior triava entre 0.01 i 10 segons el fold (superfície plana). |
| Random Forest (300 arbres) | max_features ∈ {sqrt, 0.1, 0.3} × min_samples_leaf ∈ {1, 3, 5} | max_features = quantes paraules mira cada divisió; min_samples_leaf = regularització directa (fulles més grans). Els arbres no s'ajusten (més no empitjora). max_depth es treu (redundant). Inclou el de W2. |
| SVM-RBF | C ∈ {1, 10, 100} × gamma = f/d, f ∈ {0.03, 0.1, 0.3, 1} | gamma relativa a d=k (f=1 ≈ `scale`, el de W2). L'imbricat triava 0.1/d als 5 folds i C=10-100: la graella s'hi centra i afegeix valors més regularitzats. |

Sortides (`results/classifiers/<feature>/`): `cerca_hiperparametres.csv` (mitjana, std, mín, màx, train, Δ aparellat amb el millor del model i veredicte), `metriques.csv` (el millor de cada model i la millora vs. el default de W2), `comparacio_millors.csv` (els tres millors entre ells), `cerca_<model>.png`, `comparacio.png`, `folds.png` (accuracy de cada fold i caixes), matrius de confusió out-of-fold, `best_hyperparams.json`, `analisi.md`.

**Preu de no imbricar:** la mitjana del valor triat és lleugerament optimista (s'ha triat el màxim de diverses mitjanes sobre els mateixos folds). Per això l'anàlisi diu quants valors són indistingibles del millor; la xifra honesta serà la del test (W4).

## Detalls de disseny que cal conèixer

* **Per què el diccionari es reajusta a cada fold.** El K-Means és «aprendre» dels frames. Si s'ajustés amb tot train+val abans de partir, el fold de validació ja hauria influït el vocabulari (fuga d'informació).
* **Graella de gamma de l'SVM.** A W2 era absoluta (0.01…1) i amb k=500 `gamma='scale'` ≈ 0.002 era més petit que tots els valors: mai es va explorar per sota. Ara gamma = f/d (d = k).
* **Control de hop.** A W2, n_fft i solapament canviaven alhora el nombre de frames. 256/50% i 512/75% (hop 128) i 512/50% i 1024/75% (hop 256) tenen el mateix nombre de frames: `analisi.md` els compara.
* **n_mels.** Amb n_fft=256 només hi ha 129 bins: s'usen 64 bandes mel (128 a 512 i 1024). És un canvi de preprocessament.
* **SIFT: punts fixos o punts d'interès (un sol codi, un interruptor).** A `src/config.py`, `SIFT_MODE = "dens"` posa els punts en una graella fixa (`SIFT_STEP`, `SIFT_SIZE` són els valors de partida; l'escombrat prova la graella de step × size i la millor es fa servir automàticament); `SIFT_MODE = "detectat"` deixa que SIFT detecti els punts d'interès (`SIFT_NFEATURES`, `SIFT_CONTRAST`, `SIFT_EDGE`, `SIFT_SIGMA`). Cada mode només fa servir els seus paràmetres (està comentat a `config.py`). La memòria cau inclou mode i paràmetres, així que canviar-ne un recalcula els descriptors. Per comparar els dos modes: executa `01_sweep.py --feature img` amb un mode, reanomena `results/sweep/img` (p. ex. `img_dens`), canvia el mode i torna a executar. `inspect_image.py` dibuixa els punts del mode actiu.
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

* **Codi:** escombrat en dues etapes i validació creuada per hiperparàmetre **provats de punta a punta amb dades sintètiques** (`00_run_all.py --quick`, també `--plots-only`, `inspect_image.py` i `get_bovw_dataset` amb la configuració SIFT triada).
* **Justificació de la k fixa:** calculada amb **dades reals** (graella completa anterior de GTZAN): `results/sweep/justificacio_k_fixa.md`.
* **Pendent:** executar `python W3/BlocA/experiments/00_run_all.py` amb GTZAN per omplir `results/sweep`, `confidence`, `classifiers` i `comparison` amb el protocol nou, i completar D7, D8 i D10 al README principal. Els resultats del protocol anterior són a `results/anterior_graella_completa/`.
