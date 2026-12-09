# W3 · Setmana 3

| Bloc | Contingut | Estat |
|---|---|---|
| [`BlocA/`](BlocA/) | Refinament del classificador: imatge amb SIFT, finestra/k reduïts, K-fold i classificadors ajustats (mateixos experiments que W2) | ✅ codi llest, falta executar amb GTZAN |
| `BlocB/` | Entrenament no supervisat (K-Means, aglomeratiu, GMM; 5–20 grups; silhouette). Reutilitza `BlocA/src/pipeline.py` | ⏳ pendent |
| `BlocC/` | Mateix pipeline sobre el subconjunt FMA, partint per artista (`src/` propi) | ⏳ pendent |

Cada bloc té el seu `src/`, `experiments/`, `results/` i `README.md`. B pot reutilitzar el `src/` d'A; C en tindrà un de propi perquè canvien la càrrega de dades i la partició.
