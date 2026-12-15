# Anàlisi final W2 + W3 (gràfics de resultats)

Només **llegeix** els CSV/JSON de `W2/results` i `W3/BlocA/results` (no en modifica cap). Escriu a `analisi_final/results/`.

```bash
python W3/BlocA/analisi_final/00_run_all.py          # tot
python W3/BlocA/analisi_final/01_sweep.py --feature mfcc   # només un bloc/feature
```
Si no troba `W2/results/sweep/<f>/sweep_<f>.csv` (o altres de W2) usa els valors del README (D3–D6) i ho indica; amb el CSV de W2 els gràfics s'omplen amb dades reals. Configuració triada pel grup: `CHOSEN` a `_common.py`.

| Script | Gràfics | Respon a |
|---|---|---|
| 01_sweep | `k_encadenat_*`, `finestra_encadenada_*`, `solapament_*`, `rànquing_*`, `pareto_cost_*`, `cost_frames_temps_*`, `cost_k_*`, `sift_parametres_img` | corbes contínues k 10→3000 i n_fft 128→4096; solapament; cost |
| 02_confidence | `topk_`, `calibratge_`, `parelles_confoses` | W2 vs W3 |
| 03_classifiers | `classificadors_W2_vs_W3`, `hiperparametres_*`, `sensibilitat_hiperparametres`, `default_vs_ajustat`, `diferencies_aparellades_caracteristiques`, `f1_per_genere`, `matrius_confusio_*` | per què varien poc els hiperparàmetres |
| 04_comparison | `per_que_mfcc_o_mel`, `soroll_i_poder_estadistic`, `taula_decisio_finestra` | MFCC vs mel, decisió per cost |

## Respostes als comentaris
- **MFCC vs mel**: `01_millor_per_caracteristica` = màxim de ~25 configuracions amb UNA validació de 150 pistes (RF, ±7 pts, optimisme del màxim). `comparacio.png` = K-fold de 849 pistes i millor classificador. Mesuren coses diferents i la diferència (≈1–3 pts) és dins del soroll: no hi ha un guanyador demostrable. `per_que_mfcc_o_mel.png` ho mostra.
- **k i n_fft "plans"**: cada setmana veia només un tros (k 200–3000, n_fft 128–1024). Els gràfics encadenats junten W2+W3 amb el desplaçament de nivell indicat i marquen el plateau.
- **Solapament**: sense efecte detectable a l'accuracy però frames i temps pugen ×(≈2–3) → criteri de parsimònia (25%).
- **Tot dins del soroll, quin anàlisi?** Equivalència + cost (Pareto), efectes grans (k petita, size SIFT, SVM infraajustat), diferències aparellades per fold i poder estadístic (`soroll_i_poder_estadistic`).
- **Hiperparàmetres que no varien**: train≈1.0 a tota la graella; només importa quan s'infraajusta (`sensibilitat_hiperparametres`).
- **Atenció (elecció 1024/25% + mel)**: a log-mel 1024/25% no va passar a l'etapa 2 (0.667 a k=1000, rang 10/12) i a MFCC sí. `taula_decisio_finestra` i `pareto_cost_*` ho comprovan: pel criteri de cost la defensa és més sòlida per MFCC (20 dimensions, config. barata dins del soroll). Per triar mel caldria provar-la o argumentar-ho amb un altre criteri.
