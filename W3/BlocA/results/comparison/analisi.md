# Comparació automàtica de característiques

_Cada característica es compara amb la seva millor configuració triada amb K-fold (RF). Xifres calculades automàticament; la interpretació va al README (D7)._

| Característica | Dim./frame | Millor config | Accuracy | Macro F1 | Std folds |
|---|---|---|---|---|---|
| MFCC (20) | 20 | k=1000, fft=256, ov=50% | 0.695 | 0.688 | 0.038 |
| Log-mel (40) | 40 | k=1000, fft=1024, ov=75% | 0.667 | 0.657 | 0.048 |
| Imatge · SIFT dens (128) | 128 | k=500 | 0.570 | 0.560 | 0.040 |

## Diferències entre característiques vs. soroll

- MFCC (20) − Log-mel (40): +2.8 punts; marge ≈ ±4.4 punts → **dins del soroll (no es pot afirmar que n'hi hagi una de millor)**.
- Log-mel (40) − Imatge · SIFT dens (128): +9.7 punts; marge ≈ ±4.6 punts → **supera el soroll**.

## Precaucions

- La millor configuració de cada característica s'ha triat amb els mateixos folds on es compara: optimisme igual per a totes, però real.
- Les dimensions per frame difereixen (20, 40, 128): no és una comparació «a igual nombre de dimensions».
- A la imatge, un «frame» és un descriptor SIFT 2D (no una columna com a W2): compareu amb els resultats de W2 (0.591) abans d'atribuir la millora al canvi.
- Tot sobre GTZAN: la fuga per artista afecta per igual totes les característiques; el Bloc C (FMA per artista) i W4 ho aclariran.
