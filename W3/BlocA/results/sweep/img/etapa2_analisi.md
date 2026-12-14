# Escombrat · etapa 2 (k) · Imatge · SIFT dens (128)

_Xifres calculades automàticament. La interpretació va al README (D8)._

- Sense K-fold: una sola partició train -> validation (150 pistes de validation).
- Configuracions de l'etapa 1 que hi passen: 5; k ∈ [200, 500, 1000, 2000, 3000]; les files amb k=1000 són les de l'etapa 1.
- **Millor combinació: step=8, size=8, k=1000 → 0.647** (EE ±0.039), macro F1 0.643. És la que fan servir automàticament 02, 03 i el Bloc B.

## Accuracy de validation (± EE) per configuració i k

| Configuració | k=200 | k=500 | k=1000 | k=2000 | k=3000 | millor k |
|---|---|---|---|---|---|---|
| step=8, size=8 | 0.627 ± 0.039 | 0.633 ± 0.039 | 0.647 ± 0.039 | 0.627 ± 0.039 | 0.607 ± 0.040 | 1000 |
| step=12, size=8 | 0.647 ± 0.039 | 0.627 ± 0.039 | 0.600 ± 0.040 | 0.613 ± 0.040 | 0.573 ± 0.040 | 200 |
| step=16, size=8 | 0.573 ± 0.040 | 0.620 ± 0.040 | 0.587 ± 0.040 | 0.607 ± 0.040 | 0.600 ± 0.040 | 500 |
| step=12, size=16 | 0.580 ± 0.040 | 0.527 ± 0.041 | 0.613 ± 0.040 | 0.547 ± 0.041 | 0.553 ± 0.041 | 1000 |
| step=16, size=16 | 0.540 ± 0.041 | 0.593 ± 0.040 | 0.567 ± 0.040 | 0.573 ± 0.040 | 0.540 ± 0.041 | 500 |

## Quant aporta k

- Amb la millor configuració, el k **més petit** indistingible del millor és **k=200** (0.627; Δ = -2.0 ± 5.6 punts). Si es vol un model més barat, és l'alternativa defensable.
- Millor k vs. k=1000 (etapa 1), mateixa configuració: Δ = +0.0 ± 5.5 punts → dins del soroll.
- Temps mitjà segons k: k=200: 18.8s, k=500: 35.7s, k=1000: 68.6s, k=2000: 131.9s, k=3000: 203.5s.

## Gràfiques

- `e2_01_k_per_config.png`: corba de k per a cada configuració finalista.
- `e2_02_heatmap_config_k.png`: configuració × k.
- `e2_03_temps_k.png`: cost i millor accuracy segons k.
