# Comparació automàtica de característiques

_Cada característica es compara amb la seva millor configuració de l'escombrat en dues etapes (accuracy a validation, sense K-fold, RF). Xifres calculades automàticament; la interpretació va al README (D7)._

| Característica | Dim./frame | Millor config | Accuracy | Macro F1 | EE binomial |
|---|---|---|---|---|---|
| Log-mel (40) | 40 | fft=256, ov=50%, k=2000 | 0.753 | 0.751 | 0.035 |
| MFCC (20) | 20 | fft=256, ov=50%, k=3000 | 0.727 | 0.725 | 0.036 |
| Imatge · SIFT dens (128) | 128 | step=8, size=8, k=1000 | 0.647 | 0.643 | 0.039 |

## Diferències entre característiques vs. soroll

- Log-mel (40) − MFCC (20): +2.7 punts; marge ≈ ±9.9 punts → **dins del soroll (no es pot afirmar que n'hi hagi una de millor)**.
- MFCC (20) − Imatge · SIFT dens (128): +8.0 punts; marge ≈ ±10.5 punts → **dins del soroll (no es pot afirmar que n'hi hagi una de millor)**.

## Precaucions

- La millor configuració de cada característica s'ha triat amb la mateixa validation on es compara (150 pistes a GTZAN, EE ≈ 3.7 punts): optimisme igual per a totes, però real.
- L'escombrat és en dues etapes (k fixa i després k sobre les millors): no s'han provat totes les combinacions; una configuració descartada a l'etapa 1 podria haver anat millor amb una altra k.
- Les dimensions per frame difereixen (20, 40, 128): no és una comparació «a igual nombre de dimensions».
- A la imatge, un «frame» és un descriptor SIFT 2D (no una columna com a W2): compareu amb els resultats de W2 (0.591) abans d'atribuir la millora al canvi.
- Tot sobre GTZAN: la fuga per artista afecta per igual totes les característiques; el Bloc C (FMA per artista) i W4 ho aclariran.
