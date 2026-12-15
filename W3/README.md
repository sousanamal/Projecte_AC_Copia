# W3 · Setmana 3

| Bloc | Contingut | Estat |
|---|---|---|
| [`BlocA/`](BlocA/) | Refinament del classificador: imatge amb SIFT dens, **escombrat en dues etapes sense K-fold** (una sola validació; k fixa = 1000 → finestra/solapament o paràmetres SIFT; després k sobre les 5 millors) i **K-fold (validació creuada simple per hiperparàmetre)** només als 3 classificadors | Executat amb GTZAN (resultats a `results/`; anàlisi a `../results_definitius/`) |
| [`BlocB/`](BlocB/) | Entrenament no supervisat sobre `train+val` (849 pistes) amb **Hellinger + PCA (30D)** per a `mfcc`, `mel` i `img`: escombrat de **5–30 grups** (K-Means, Ward, Espectral i GMM `diag`), mètriques internes i externes (Silhouette, ARI, NMI, Puresa), anàlisi de certesa i projecció 2D t-SNE. Reutilitza `BlocA/src/` | Complet i executat (`results/` omplert per a `mfcc`, `mel` i `img`) |
| [`BlocC/`](BlocC/) | Split per artista vs split aleatori sobre 300 pistes de FMA (hiphop, pop, rock; 70/15/15). Per a cada partició: **escombrat sense K-fold** (k fixa → finestra; després k) i **classificadors amb validació creuada simple**; es comparen al test (`main.py`) | Executat amb FMA (300 pistes; resultats a `results/`) |
| [`results_definitius/`](results_definitius/) | **Resultats definitius W2+W3**: 10 gràfics consolidats i [anàlisi completa dels Blocs A, B i C](results_definitius/ANALISI_RESULTATS.md). Només llegeix els CSV existents | Complet |

Cada bloc té el seu `src/`, `experiments/`, `results/` i `README.md`. B pot reutilitzar el `src/` d'A; C en té un de propi (`BlocC/src/`, amb la mateixa API que el d'A) perquè canvien la càrrega de dades i la partició (per artista).

**Canvis d'aquesta versió (A i C):** l'escombrat ja no és la graella completa k × finestra sinó dues etapes, i ja **no fa K-fold**: només una partició train → validation
(`01_sweep.py --etapa 1|2`, justificació de la k fixa a `justifica_k_fixa.py`), i `03_classifiers.py` ja no fa K-fold
imbricat sinó validació creuada simple per valor d'hiperparàmetre (mitjana i estabilitat entre folds). Detalls a cada README i a D8/D10 del README principal.

**Canvis al Bloc B (D11 i D13):** s'amplia l'escombrat a **5–30 grups** incorporant el **Clustering Espectral**, s'aplica **Hellinger + PCA (30D)** sobre les tres modalitats (`mfcc`, `mel`, `img`), s'ajusta el GMM a `covariance_type="diag"` per evitar el col·lapse de certesa i s'usa l'ARI com a criteri principal de selecció. Detalls a BlocB/README.md i a D13 del README principal.
