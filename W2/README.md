# W2 · Validació correcta, paràmetres i comparació de models

Tots els scripts s'executen **des de l'arrel del repositori**. `00_run_all.py` els encadena per a MFCC, log-mel i imatge.

## Scripts i resultats

| Pas | Script | Resultats (a `results/`) |
|---|---|---|
| D3/D4 · k, finestra, solapament (validation) | `experiments/01_sweep.py` | `sweep/<feature>/` |
| D5 · Confiança, top-k, fiabilitat, confusions | `experiments/02_confidence.py` | `confidence/<feature>/` |
| D6 · Classificadors (RF, NB, kNN, LogReg, SVM) | `experiments/03_classifiers.py` | `classifiers/<feature>/` |
| D4 · MFCC vs log-mel vs imatge | `experiments/04_compare_features.py` | `comparison/` |

`<feature>` = `mfcc`, `mel` (log-mel-espectrograma de l'àudio) o `img` (imatges de Kaggle; cal
`descarregar_dades/download_spectrograms.py`; només varia k, perquè la imatge ja està calculada).

### `results/sweep/<feature>/`
`sweep_<feature>.csv` (dades crues) · `ranking.csv` · `analisi.md` (xifres clau i soroll de la validació) ·
`01_k.png` només varia k · `02a_finestra_mida.png` i `02b_finestra_solapament.png` només varia la finestra ·
`03a_combinacions_k_finestra.png` i `03b_top10_configuracions.png` combinacions ·
`04a_matriu_nfft_k.png` i `04b_matriu_nfft_solapament.png` matrius (heatmaps) · `05a_3d_k_nfft.png` i `05b_3d_solapament_nfft.png` 3D.

### `results/confidence/<feature>/`
`01_histograma_confianca.png` · `02_fiabilitat.png` · `03_accuracy_cobertura.png` · `04_top_k.png` ·
`05_matriu_confusio.png` · `resum.csv` · `parelles_confoses.csv` · `config.json`.

### `results/classifiers/<feature>/`
`metriques.csv` · `metriques_per_classe.csv` · `comparacio.png` · `svm_graella.csv/.png` ·
`matriu_<model>.png/.csv` (una per model) · `config.json`.

### `results/comparison/`
`comparacio.csv` · `01_millor_per_caracteristica.png` · `02_corbes_k.png` · `03_efecte_finestra.png` ·
`04_classificadors_per_caracteristica.png` · `05_top_k_per_caracteristica.png` · `06_f1_per_genere.png` · `analisi.md`.

## Quines dades i quin preprocessament usen els classificadors

1. Característiques per frame de cada pista (MFCC / log-mel / columnes de la imatge).
2. `StandardScaler` + K-Means (k clústers) ajustats **només amb frames de train**.
3. Cada pista → histograma normalitzat de k paraules (BoAW).
4. Els classificadors s'entrenen amb els histogrames de **train** i s'avaluen amb els de **validation**.
5. Preprocessament propi: Random Forest i Gaussian NB, cap; kNN, regressió logística i SVM, `StandardScaler` sobre els histogrames.
6. Només l'SVM s'ajusta (graella C × gamma a validation). La configuració (feature, n_fft, solapament, k) és la **millor del sweep**
   i es desa a `config.json`.

## Ordre recomanat

```bash
python W2/experiments/00_run_all.py --quick     # prova ràpida
python W2/experiments/00_run_all.py             # execució completa (el sweep és la part lenta)
python W2/experiments/00_run_all.py --sweep plots   # refà gràfiques/anàlisi sense recalcular el sweep
```

Si teniu `sweep_<feature>.csv` de l'estructura antiga (`W2/results/sweep_<feature>.csv`), `01_sweep.py --plots-only`
el copia a la nova ubicació i no cal repetir el sweep. Podeu esborrar els fitxers antics de `W2/results/` (menys `split.json`).

`src/` conté el codi reutilitzable: `config.py`, `cleaning.py`, `features.py`, `data.py` (partició fixa), `boaw.py` i `evaluation.py`.
Decisions D3–D6 al [README principal](../README.md).
