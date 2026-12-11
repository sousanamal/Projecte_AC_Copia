# W3 · Setmana 3

| Bloc | Contingut | Estat |
|---|---|---|
| [`BlocA/`](BlocA/) | Refinament del classificador: imatge amb SIFT dens, **escombrat en dues etapes sense K-fold** (una sola validació; k fixa = 1000 → finestra/solapament o paràmetres SIFT; després k sobre les 5 millors) i **K-fold (validació creuada simple per hiperparàmetre)** només als 3 classificadors | ✅ codi llest i provat (sintètic); falta executar el protocol nou amb GTZAN (l'anterior és a `results/anterior_graella_completa/`) |
| `BlocB/` | Entrenament no supervisat (K-Means, aglomeratiu, GMM; 5–20 grups; silhouette). Reutilitza `BlocA/src/pipeline.py` | ⏳ pendent |
| [`BlocC/`](BlocC/) | Split per artista vs split aleatori sobre 300 pistes de FMA (hiphop, pop, rock; 70/15/15). Per a cada partició: **escombrat sense K-fold** (k fixa → finestra; després k) i **classificadors amb validació creuada simple**; es comparen al test (`main.py`) | ✅ codi llest i provat (sintètic); falta executar el protocol nou amb l'àudio FMA |

Cada bloc té el seu `src/`, `experiments/`, `results/` i `README.md`. B pot reutilitzar el `src/` d'A; C en té un de propi (`BlocC/src/`, amb la mateixa API que el d'A) perquè canvien la càrrega de dades i la partició (per artista).

**Canvis d'aquesta versió (A i C):** l'escombrat ja no és la graella completa k × finestra sinó dues etapes, i ja **no fa K-fold**: només una partició train → validation
(`01_sweep.py --etapa 1|2`, justificació de la k fixa a `justifica_k_fixa.py`), i `03_classifiers.py` ja no fa K-fold
imbricat sinó validació creuada simple per valor d'hiperparàmetre (mitjana i estabilitat entre folds). Detalls a cada README i a D8/D10 del README principal.
