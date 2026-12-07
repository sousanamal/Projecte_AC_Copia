# W3 · Refinament, aprenentatge no supervisat i split per artista

Tres blocs independents; **cada bloc té el seu codi, els seus resultats i el seu README**.

| Bloc | Contingut | Estat |
|---|---|---|
| [`BlocA/`](BlocA/) | Refinament del classificador supervisat: imatge amb patrons (SIFT/patches), finestra i k, K-fold, ajust de classificadors | ✅ codi llest (cal executar-lo amb les dades reals) |
| `BlocB/` | Entrenament no supervisat (K-Means, aglomeratiu, GMM; 5–20 grups; silhouette) amb la configuració d'A | ⏳ pendent |
| `BlocC/` | Tot el pipeline sobre el subconjunt FMA, partint per artista | ⏳ pendent |

## Estructura prevista

```text
W3/
├── README.md
├── BlocA/   src/ · experiments/ · results/ · README.md
├── BlocB/   codi/ · results/ · README.md      <- pot importar el src/ de BlocA
└── BlocC/   src/ · experiments/ · results/ · README.md   <- el src/ pot canviar (split per artista)
```

Sobre la pregunta del `src/`: té sentit que **A tingui el seu `src/`** (codi reutilitzable), que **B el reutilitzi**
(afegint `sys.path` cap a `W3/BlocA`, com fan els experiments) i que **C tingui una còpia pròpia**, perquè allà
canvien la càrrega de dades (MP3 + metadades d'artista) i la partició. Així cap bloc depèn de l'estat intern d'un altre
excepte B → A, que és explícit.

## Ordre dins del Bloc A i com alimenta els altres

`A1 imatge` → `A2 finestra/k` → `A3 K-fold` → `A4 classificadors`.
A2 escriu `top_configs.csv` (10 millors configuracions) i `best_config.json`; A4 escriu `best_hyperparams.json`.
**B usa la millor configuració d'A; C agafa les 5–10 de `top_configs.csv`.**
