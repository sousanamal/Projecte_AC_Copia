# W3 · Setmana 3

| Bloc | Contingut | Estat |
|---|---|---|
| [`BlocA/`](BlocA/) | Refinament del classificador: imatge amb SIFT, finestra/k reduïts, K-fold i classificadors ajustats (mateixos experiments que W2) | ✅ codi llest, falta executar amb GTZAN |
| `BlocB/` | Entrenament no supervisat (K-Means, aglomeratiu, GMM; 5–20 grups; silhouette). Reutilitza `BlocA/src/pipeline.py` | ⏳ pendent |
| [`BlocC/`](BlocC/) | Split per artista sobre el subconjunt FMA (hiphop, pop, rock; 70/15/15) i dades en el mateix format que el Bloc A, per reutilitzar-ne el pipeline (`src/` propi) | ✅ split i dades llestos, falta executar amb l'àudio FMA i el pipeline |

Cada bloc té el seu `src/`, `experiments/`, `results/` i `README.md`. B pot reutilitzar el `src/` d'A; C en té un de propi (`BlocC/src/`, amb la mateixa API que el d'A) perquè canvien la càrrega de dades i la partició (per artista).
