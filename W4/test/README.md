# W4 · Avaluació final al test (`W4/test/`)

Una sola ordre, des de l'arrel del repositori (amb GTZAN a `data/genres_original/` i `data/features_30_sec.csv`):

```bash
python W4/test/run_test.py          # --refit per reajustar el vocabulari i l'SVM; --features-csv RUTA; --n-boot N
```

Configuració definitiva (res no s'optimitza): MFCC, n_fft=1024, solapament 25 % (hop 768), k=1000, SVM-RBF amb C=100 i
gamma_f=0.03 (gamma de `SVC` = gamma_f/k = 3·10⁻⁵, com a `W4/Classificador final`). El test és el de `W2/results/split.json`.

| Fitxer | Funció |
|---|---|
| `settings.py` | rutes i constants (configuració final, bootstrap, anàlisi) |
| `run_test.py` | comprovacions, ajust/càrrega **només amb train**, prediccions, orquestració |
| `analysis.py` | mètriques, IC (Wilson, Clopper-Pearson), bootstrap, marges SVM, anàlisi acústica |
| `plots.py` | gràfics (`results/figures/`) |
| `report.py` | `results/informe_w4.md` (resultats + conclusions) |

Reutilitza `W3/BlocA/src` (dades, MFCC amb memòria cau, K-Means/BoAW) i `make_model` de `W4/Classificador final/experiment.py`.
Els artefactes (`artifacts/`, no es pugen) només es reutilitzen si la metadada (config + hash de les pistes de train) coincideix.
`features_30_sec.csv` només s'usa per descriure els errors a posteriori.
