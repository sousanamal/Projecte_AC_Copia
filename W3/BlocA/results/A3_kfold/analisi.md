# Anàlisi automàtica A3 · K-fold vs validació única

_Xifres calculades automàticament; la interpretació va al README del Bloc A (D9)._

| Configuració | Paràmetres | Validació única | EE binomial (n≈150) | K-fold (mitjana ± std) | EE K-fold (std/√K) | EE binomial agrupat (n≈850) | Rang entre folds |
|---|---|---|---|---|---|---|---|
| A2 millor | n_fft=512, ov=50%, k=1000 | 0.660 | ±0.039 | 0.686 ± 0.020 | ±0.009 | ±0.016 | 0.653–0.706 |
| W1 baseline | n_fft=2048, ov=50%, k=10 | 0.460 | ±0.041 | 0.461 ± 0.037 | ±0.016 | ±0.017 | 0.424–0.500 |
| W2 millor | n_fft=512, ov=50%, k=500 | 0.707 | ±0.037 | 0.671 ± 0.039 | ±0.018 | ±0.016 | 0.629–0.729 |

## Diferències aparellades entre configuracions (mateixos folds)

| A − B | Δ (pts) | EE | A millor en | veredicte |
|---|---|---|---|---|
| W1 baseline − A2 millor | -22.5 | 2.3 | 0/5 folds | supera el soroll |
| W2 millor − A2 millor | -1.4 | 1.7 | 1/5 folds | dins del soroll |
| W2 millor − W1 baseline | +21.1 | 2.8 | 5/5 folds | supera el soroll |

- Ordre amb una validació: W2 millor > A2 millor > W1 baseline
- Ordre amb K-fold: A2 millor > W2 millor > W1 baseline
- L'EE binomial agrupat (n≈850) és un indicador de la precisió assolible amb tot train+val; no té en compte la correlació entre folds.

## Precaucions

- K-fold redueix el soroll de la mesura però NO elimina la fuga per artista de GTZAN (aquesta només es veu al Bloc C).
- Cada fold reajusta el diccionari (K-Means) només amb el train del fold: és més car però evita fuga.
