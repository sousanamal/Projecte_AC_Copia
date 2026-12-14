# k a les característiques (split random; cadascuna amb la seva millor configuració de l'etapa 1)

| Característica | Configuració | k=200 | k=500 | k=1000 | k=2000 | k=3000 | Millor |
|---|---|---|---|---|---|---|---|
| MFCC (20) | fft=256, ov=25% | 0.622 ± 0.072 | 0.600 ± 0.073 | 0.644 ± 0.071 | 0.600 ± 0.073 | 0.622 ± 0.072 | k=1000 (0.644) |
| Log-mel (40) | fft=1024, ov=50% | 0.556 ± 0.074 | 0.644 ± 0.071 | 0.644 ± 0.071 | 0.600 ± 0.073 | 0.533 ± 0.074 | k=500 (0.644) |
