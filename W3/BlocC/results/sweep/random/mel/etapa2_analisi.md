# Escombrat · etapa 2 (k) · Log-mel (40) · split random

_Xifres calculades automàticament. La interpretació va al README (D8)._

- Sense K-fold: una sola partició train -> validation (45 pistes de validation).
- Configuracions de l'etapa 1 que hi passen: 5; k ∈ [200, 500, 1000, 2000, 3000]; les files amb k=1000 són les de l'etapa 1.
- **Millor combinació: fft=1024, ov=50%, k=500 → 0.644** (EE ±0.071), macro F1 0.633. És la que fan servir els classificadors i la comparació de splits.

## Accuracy de validation (± EE) per configuració i k

| Configuració | k=200 | k=500 | k=1000 | k=2000 | k=3000 | millor k |
|---|---|---|---|---|---|---|
| fft=1024, ov=50% | 0.556 ± 0.074 | 0.644 ± 0.071 | 0.644 ± 0.071 | 0.600 ± 0.073 | 0.533 ± 0.074 | 500 |
| fft=512, ov=25% | 0.600 ± 0.073 | 0.578 ± 0.074 | 0.622 ± 0.072 | 0.511 ± 0.075 | 0.578 ± 0.074 | 1000 |
| fft=128, ov=75% | 0.622 ± 0.072 | 0.622 ± 0.072 | 0.600 ± 0.073 | 0.578 ± 0.074 | 0.600 ± 0.073 | 200 |
| fft=128, ov=50% | 0.600 ± 0.073 | 0.556 ± 0.074 | 0.600 ± 0.073 | 0.511 ± 0.075 | 0.578 ± 0.074 | 200 |
| fft=256, ov=25% | 0.556 ± 0.074 | 0.578 ± 0.074 | 0.578 ± 0.074 | 0.600 ± 0.073 | 0.511 ± 0.075 | 2000 |

## Quant aporta k

- Amb la millor configuració, el k **més petit** indistingible del millor és **k=200** (0.556; Δ = -8.9 ± 10.3 punts). Si es vol un model més barat, és l'alternativa defensable.
- Millor k vs. k=1000 (etapa 1), mateixa configuració: Δ = +0.0 ± 10.1 punts → dins del soroll.
- Temps mitjà segons k: k=200: 7.6s, k=500: 12.0s, k=1000: 18.6s, k=2000: 40.8s, k=3000: 58.5s.

## Gràfiques

- `e2_01_k_per_config.png`: corba de k per a cada configuració finalista.
- `e2_02_heatmap_config_k.png`: configuració × k.
- `e2_03_temps_k.png`: cost i millor accuracy segons k.
