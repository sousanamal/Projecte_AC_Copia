# k a les tres característiques (cadascuna amb la seva millor configuració de l'etapa 1)

| Característica | Configuració | k=200 | k=500 | k=1000 | k=2000 | k=3000 | Millor |
|---|---|---|---|---|---|---|---|
| MFCC (20) | fft=256, ov=50% | 0.653 ± 0.039 | 0.693 ± 0.038 | 0.713 ± 0.037 | 0.713 ± 0.037 | 0.727 ± 0.036 | k=3000 (0.727) |
| Log-mel (40) | fft=256, ov=50% | 0.673 ± 0.038 | 0.673 ± 0.038 | 0.693 ± 0.038 | 0.753 ± 0.035 | 0.740 ± 0.036 | k=2000 (0.753) |
| Imatge · SIFT dens (128) | step=8, size=8 | 0.627 ± 0.039 | 0.633 ± 0.039 | 0.647 ± 0.039 | 0.627 ± 0.039 | 0.607 ± 0.040 | k=1000 (0.647) |
