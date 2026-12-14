# Informe del Bloc C (300 pistes): split per artista vs split aleatori

## Comprovacions

| Estratègia | Artistes compartits train/val/test | Folds amb artistes compartits | Test dins dels folds | % val amb artista a train | % test amb artista a train |
|---|---|---|---|---|---|
| artist | 0 | 0/5 | no | 0.0% | 0.0% |
| random | 27 | 5/5 | no | 37.8% | 28.9% |

## Calibració (02_sweep_i_models.py)

Escombrat **sense K-fold** (train → validation) i classificadors amb **validació creuada simple** (5 folds).

| Estratègia | Característica | Millor configuració (escombrat) | Millor classificador (CV) | Accuracy CV ± std |
|---|---|---|---|---|
| artist | mfcc | {'n_fft': 256, 'overlap': 0.75, 'k': 1000} | Random Forest (max_features=sqrt, min_samples_leaf=1) | 0.635 ± 0.112 |
| artist | mel | {'n_fft': 128, 'overlap': 0.25, 'k': 200} | Random Forest (max_features=0.3, min_samples_leaf=1) | 0.600 ± 0.086 |
| random | mfcc | {'n_fft': 256, 'overlap': 0.25, 'k': 1000} | Random Forest (max_features=0.3, min_samples_leaf=1) | 0.671 ± 0.064 |
| random | mel | {'n_fft': 1024, 'overlap': 0.5, 'k': 500} | Random Forest (max_features=sqrt, min_samples_leaf=1) | 0.635 ± 0.018 |

## Millor combinació de cada estratègia (03_comparacio_splits.py)

| strategy | feature | classifier | params | n_fft | overlap | k | validation_accuracy_selection |
|---|---|---|---|---|---|---|---|
| random | mel | random_forest | {'max_features': 'sqrt', 'min_samples_leaf': 1} | 1024 | 0.500 | 500 | 0.644 |
| artist | mfcc | random_forest | {'max_features': 'sqrt', 'min_samples_leaf': 1} | 256 | 0.750 | 1000 | 0.667 |

| strategy | test | train | val |
|---|---|---|---|
| artist | 0.511 | 1.000 | 0.667 |
| random | 0.711 | 1.000 | 0.644 |

- Diferència al test (random − artist): **+20.0 punts**. Com més gran, més inflava l'accuracy la fuga per artista del split aleatori. Amb 45 pistes de test, l'error estàndard és ≈ 7 punts per estratègia.
