# Comparació automàtica de característiques

_Cada característica es compara amb la seva millor configuració triada a validation (RF). Xifres calculades automàticament; la interpretació va al README (D4)._

| Característica | Dim./frame | Millor config | Val acc | Macro F1 | Std llavors |
|---|---|---|---|---|---|
| MFCC (20) | 20 | k=500, fft=512, ov=50% | 0.718 | 0.714 | 0.019 |
| Log-mel (40) | 40 | k=500, fft=512, ov=50% | 0.711 | 0.707 | 0.015 |
| Imatge d'espectrograma (64) | 64 | k=50 | 0.591 | 0.590 | 0.023 |

## Diferències entre característiques vs. soroll de la validació

- MFCC (20) − Log-mel (40): +0.7 punts; marge ≈ ±10.2 punts → **dins del soroll (no es pot afirmar que n'hi hagi una de millor)**.
- Log-mel (40) − Imatge d'espectrograma (64): +12.0 punts; marge ≈ ±10.7 punts → **supera el soroll**.

_Marge calculat com a error estàndard binomial de cada accuracy (n = pistes de validation), combinat sense aparellar: és conservador perquè les dues avaluacions usen les mateixes pistes._

## Precaucions

- La millor configuració de cada característica s'ha triat a la mateixa validation on es compara: optimisme igual per a totes, però real.
- MFCC (20), log-mel (40) i imatge (64) tenen dimensions de frame diferents; no és una comparació «a igual nombre de dimensions».
- Les imatges de Kaggle són espectrogrames ja renderitzats (colormap → escala de grisos, possibles marges): poden perdre informació respecte al log-mel de l'àudio.
- Tot sobre GTZAN: la fuga per artista afecta per igual totes les característiques; el test fora de distribució (W4) és el que ho aclarirà.
