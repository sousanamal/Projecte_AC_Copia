# Escombrat · etapa 2 (k) · Log-mel (40)

_Xifres calculades automàticament. La interpretació va al README (D8)._

- Sense K-fold: una sola partició train -> validation (150 pistes de validation).
- Configuracions de l'etapa 1 que hi passen: 5; k ∈ [200, 500, 1000, 2000, 3000]; les files amb k=1000 són les de l'etapa 1.
- **Millor combinació: fft=256, ov=50%, k=2000 → 0.753** (EE ±0.035), macro F1 0.751. És la que fan servir automàticament 02, 03 i el Bloc B.

## Accuracy de validation (± EE) per configuració i k

| Configuració | k=200 | k=500 | k=1000 | k=2000 | k=3000 | millor k |
|---|---|---|---|---|---|---|
| fft=256, ov=50% | 0.673 ± 0.038 | 0.673 ± 0.038 | 0.693 ± 0.038 | 0.753 ± 0.035 | 0.740 ± 0.036 | 2000 |
| fft=256, ov=75% | 0.680 ± 0.038 | 0.693 ± 0.038 | 0.727 ± 0.036 | 0.740 ± 0.036 | 0.720 ± 0.037 | 2000 |
| fft=512, ov=75% | 0.693 ± 0.038 | 0.687 ± 0.038 | 0.693 ± 0.038 | 0.720 ± 0.037 | 0.720 ± 0.037 | 2000 |
| fft=512, ov=50% | 0.693 ± 0.038 | 0.720 ± 0.037 | 0.693 ± 0.038 | 0.700 ± 0.037 | 0.713 ± 0.037 | 500 |
| fft=1024, ov=50% | 0.633 ± 0.039 | 0.713 ± 0.037 | 0.693 ± 0.038 | 0.680 ± 0.038 | 0.693 ± 0.038 | 500 |

## Quant aporta k

- Amb la millor configuració, el k **més petit** indistingible del millor és **k=200** (0.673; Δ = -8.0 ± 5.2 punts). Si es vol un model més barat, és l'alternativa defensable.
- Millor k vs. k=1000 (etapa 1), mateixa configuració: Δ = +6.0 ± 5.2 punts → dins del soroll.
- Temps mitjà segons k: k=200: 12.8s, k=500: 17.1s, k=1000: 36.7s, k=2000: 59.2s, k=3000: 87.9s.

## Gràfiques

- `e2_01_k_per_config.png`: corba de k per a cada configuració finalista.
- `e2_02_heatmap_config_k.png`: configuració × k.
- `e2_03_temps_k.png`: cost i millor accuracy segons k.
