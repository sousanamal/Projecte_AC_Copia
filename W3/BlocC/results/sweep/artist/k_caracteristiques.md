# k a les característiques (split artist; cadascuna amb la seva millor configuració de l'etapa 1)

| Característica | Configuració | k=200 | k=500 | k=1000 | k=2000 | k=3000 | Millor |
|---|---|---|---|---|---|---|---|
| MFCC (20) | fft=256, ov=75% | 0.644 ± 0.071 | 0.556 ± 0.074 | 0.711 ± 0.068 | 0.644 ± 0.071 | 0.644 ± 0.071 | k=1000 (0.711) |
| Log-mel (40) | fft=128, ov=25% | 0.689 ± 0.069 | 0.689 ± 0.069 | 0.644 ± 0.071 | 0.622 ± 0.072 | 0.600 ± 0.073 | k=200 (0.689) |
