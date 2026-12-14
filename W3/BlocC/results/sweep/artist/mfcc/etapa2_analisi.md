# Escombrat · etapa 2 (k) · MFCC (20) · split artist

_Xifres calculades automàticament. La interpretació va al README (D8)._

- Sense K-fold: una sola partició train -> validation (45 pistes de validation).
- Configuracions de l'etapa 1 que hi passen: 5; k ∈ [200, 500, 1000, 2000, 3000]; les files amb k=1000 són les de l'etapa 1.
- **Millor combinació: fft=256, ov=75%, k=1000 → 0.711** (EE ±0.068), macro F1 0.711. És la que fan servir els classificadors i la comparació de splits.

## Accuracy de validation (± EE) per configuració i k

| Configuració | k=200 | k=500 | k=1000 | k=2000 | k=3000 | millor k |
|---|---|---|---|---|---|---|
| fft=256, ov=75% | 0.644 ± 0.071 | 0.556 ± 0.074 | 0.711 ± 0.068 | 0.644 ± 0.071 | 0.644 ± 0.071 | 1000 |
| fft=512, ov=50% | 0.600 ± 0.073 | 0.600 ± 0.073 | 0.667 ± 0.070 | 0.667 ± 0.070 | 0.578 ± 0.074 | 2000 |
| fft=1024, ov=50% | 0.622 ± 0.072 | 0.622 ± 0.072 | 0.667 ± 0.070 | 0.622 ± 0.072 | 0.600 ± 0.073 | 1000 |
| fft=512, ov=25% | 0.622 ± 0.072 | 0.644 ± 0.071 | 0.644 ± 0.071 | 0.622 ± 0.072 | 0.556 ± 0.074 | 1000 |
| fft=1024, ov=75% | 0.644 ± 0.071 | 0.600 ± 0.073 | 0.622 ± 0.072 | 0.644 ± 0.071 | 0.644 ± 0.071 | 3000 |

## Quant aporta k

- Amb la millor configuració, el k **més petit** indistingible del millor és **k=200** (0.644; Δ = -6.7 ± 9.8 punts). Si es vol un model més barat, és l'alternativa defensable.
- Millor k vs. k=1000 (etapa 1), mateixa configuració: Δ = +0.0 ± 9.6 punts → dins del soroll.
- Temps mitjà segons k: k=200: 4.9s, k=500: 8.3s, k=1000: 13.1s, k=2000: 26.3s, k=3000: 41.0s.

## Gràfiques

- `e2_01_k_per_config.png`: corba de k per a cada configuració finalista.
- `e2_02_heatmap_config_k.png`: configuració × k.
- `e2_03_temps_k.png`: cost i millor accuracy segons k.
