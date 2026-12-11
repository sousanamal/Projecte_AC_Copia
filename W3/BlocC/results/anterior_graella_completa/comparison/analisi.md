# Comparació automàtica de característiques

_Cada característica es compara amb la seva millor configuració triada amb K-fold (RF). Xifres calculades automàticament; la interpretació va al README (D7)._

| Característica | Dim./frame | Millor config | Accuracy | Macro F1 | Std folds |
|---|---|---|---|---|---|
| MFCC (20) | 20 | k=2000, fft=512, ov=75% | 0.682 | 0.680 | 0.034 |
| Log-mel (40) | 40 | k=2000, fft=1024, ov=75% | 0.656 | 0.654 | 0.026 |

## Diferències entre característiques vs. soroll

- MFCC (20) − Log-mel (40): +2.6 punts; marge ≈ ±2.6 punts → **dins del soroll (no es pot afirmar que n'hi hagi una de millor)**.

## Precaucions

- La millor configuració de cada característica s'ha triat amb els mateixos folds on es compara: optimisme igual per a totes, però real.
- Les dimensions per frame difereixen (20, 40, 128): no és una comparació «a igual nombre de dimensions».
- A la imatge, un «frame» és un descriptor SIFT 2D (no una columna com a W2): compareu amb els resultats de W2 (0.591) abans d'atribuir la millora al canvi.
- Tot sobre GTZAN: la fuga per artista afecta per igual totes les característiques; el Bloc C (FMA per artista) i W4 ho aclariran.
