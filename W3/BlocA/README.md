# W3 · Bloc A — Refinament del classificador supervisat

Tots els scripts s'executen **des de l'arrel del repositori**. `00_run_all.py` els encadena.

## Què s'ha canviat respecte a W2 i per què

| Punt de la guia | Què fa el codi | On |
|---|---|---|
| **A1** Imatge: patrons en lloc de columnes | SIFT dens i *patches* 2D com a descriptors locals; vocabulari visual amb K-Means entrenat **només amb el train de cada fold**; histograma global o per **bandes de freqüència**. Es compara amb el baseline de columnes de W2 amb el mateix K-fold | `experiments/01_image_patches.py`, `src/visual.py` |
| **A2** Finestra i k | Graella **reduïda**: només MFCC + Random Forest; k ∈ {200, 500, 1000, 2000}; n_fft ∈ {256, 512, 1024}; solapament ∈ {50, 75}%. Inclou un **control de hop** | `experiments/02_window_sweep.py` |
| **A3** K-fold | K-fold estratificat (5) sobre train+validation, **el test de W2 no es toca**; el diccionari es reajusta dins de cada fold. Comparació amb la validació única de W2 | `src/data.py`, `src/cv.py`, `experiments/03_kfold_vs_single.py` |
| **A4** Classificadors | Regressió logística, Random Forest i SVM-RBF amb **K-fold imbricat** (cerca interior de 3 folds); es compara amb els hiperparàmetres de W2 | `experiments/04_tune_classifiers.py` |

(«Regressió lineal» de la guia = **regressió logística**, que és el classificador lineal de W2.)

### Decisions de disseny que cal conèixer

* **Per què descartem coses a A2.** log-mel empatava amb MFCC (W2/D4), el solapament 0 i 25% no aportava res (D3) i kNN/Naive Bayes eren clarament pitjors (D6). La graella es desplaça cap als costats on l'òptim de W2 era a la **vora** (k=500 era el màxim; n_fft=512 era el mínim).
* **Control de hop.** A W2, n_fft i solapament canviaven alhora el nombre de frames per pista. Aquí 256/50% i 512/75% tenen el mateix hop (128), igual que 512/50% i 1024/75% (256). `analisi.md` compara aquests parells: si rendeixen igual, l'efecte era el nombre de frames i no la mida de finestra.
* **n_mels segons n_fft.** Amb n_fft=256 només hi ha 129 bins, així que s'usen 64 bandes mel (128 a 512 i 1024). És un canvi de preprocessament que s'ha de tenir en compte en interpretar n_fft=256.
* **Per què K-fold i no només més soroll de validació.** Amb 150 pistes l'error estàndard era ≈ ±3,7 punts. K-fold fa servir ≈ 850 pistes per avaluar (cada pista és de validació un cop), amb **els mateixos folds per a totes les configuracions**, de manera que les diferències es poden comparar **aparellades**.
* **K-fold imbricat a A4.** Si es tria el millor de la graella i s'informa del mateix valor, el resultat és optimista. Amb el bucle interior, l'accuracy «tuned» es mesura en dades que la cerca no ha vist. L'ajust final sobre tot train+val (`best_hyperparams.json`) serveix només per **triar**, i la seva accuracy de CV és optimista.
* **Graella de gamma.** A W2 es provaven gammes absolutes (0.01, 0.1, 1) i amb k=500 `gamma='scale'` ≈ 0.002 era el valor més petit: mai es va explorar per sota. Ara gamma = f/d amb f ∈ {0.1 … 10}.
* **Hellinger.** Opcional a la graella: l'arrel quadrada de l'histograma abans de l'escalat, habitual en Bag of Words.
* **Fuga per artista.** K-fold **no** la soluciona (GTZAN no té artista). Només el Bloc C la quantifica.

## Imatges: comprova els marges

`01_image_patches.py` desa `results/A1_imatge/exemple_imatge.png` (original, gris i graella de descriptors).
Si hi ha marges/eixos, torna'l a executar amb `--crop ESQ DALT DRE BAIX` (en píxels) i compara.

## Execució

```bash
pip install -r requirements.txt                   # inclou opencv-python (SIFT)
python W3/BlocA/experiments/00_run_all.py --quick # prova ràpida (graelles petites, 3 folds)
python W3/BlocA/experiments/00_run_all.py         # complet (A2 és la part lenta)

# O pas a pas:
python W3/BlocA/experiments/01_image_patches.py --descriptors sift patch --ks 100 300 1000 --bands 1 3
python W3/BlocA/experiments/02_window_sweep.py                 # es reprèn si s'interromp
python W3/BlocA/experiments/03_kfold_vs_single.py
python W3/BlocA/experiments/04_tune_classifiers.py             # usa la millor config d'A2; o --n_fft --overlap --k
python W3/BlocA/experiments/02_window_sweep.py --plots-only    # refà gràfiques sense recalcular
```

La graella completa d'A2 són 24 configuracions × 5 folds de K-Means. Les finestres curtes amb solapament 75% donen
moltes frames per pista (≈ 10.000 amb n_fft=256): **és la part lenta i la que més memòria usa**. Es poden reduir amb `--n_ffts`, `--ks` i `--overlaps`.
Les característiques es desen a `W3/BlocA/cache/` (no es puja a GitHub).

## Sortides (`results/`)

| Carpeta | Contingut |
|---|---|
| `A1_imatge/` | `exemple_imatge.png`, `resultats_folds.csv`, `ranking.csv`, `analisi.md`, gràfiques |
| `A2_finestra/mfcc/` | `sweep_folds.csv`, `ranking.csv`, **`top_configs.csv`** (entrada de C), **`best_config.json`** (entrada de B i A4), `analisi.md`, gràfiques |
| `A3_kfold/` | `resultats_folds.csv`, `analisi.md`, gràfica |
| `A4_classificadors/` | `resultats_folds.csv`, `resum.csv`, `hiperparametres_per_fold.json`, **`best_hyperparams.json`**, `comparacio.png`, `analisi.md` |

Cada `analisi.md` porta les xifres calculades automàticament (mitjana ± std entre folds, diferències aparellades, vora de la graella, precaucions).
La **interpretació** va al decision log del [README principal](../../README.md) (D7–D10).

## Estat

El codi s'ha provat de punta a punta amb dades **sintètiques** (només per comprovar que funciona). **Els resultats reals encara s'han d'executar** amb GTZAN; per això D7–D10 tenen els camps *Result* i *Decision* per completar.
