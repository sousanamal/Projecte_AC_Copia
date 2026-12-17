# Anàlisi acústica de les confusions · W4

- Font d'errors: prediccions del test final, 150 pistes.
- Font acústica: `W4\features_30_sec.csv`, 1000 pistes GTZAN, 57 descriptors numèrics.
- Les característiques s'han estandarditzat globalment abans de comparar els perfils; la similitud cosinus es calcula entre medianes per gènere.
- `fraction_errors_closer_to_pred` és la fracció d'errors més a prop de la mediana estandarditzada del gènere predit que de la del gènere real.

## Confusions observades i evidència acústica

| Real → predit | Errors | % del gènere real al test | Cosinus entre perfils | Errors més a prop del predit |
|---|---:|---:|---:|---:|
| disco → hiphop | 4 | 26.7% | 0.086 | 75.0% |
| country → blues | 3 | 20.0% | 0.664 | 33.3% |
| reggae → hiphop | 3 | 20.0% | 0.478 | 100.0% |
| hiphop → reggae | 2 | 13.3% | 0.478 | 100.0% |
| jazz → blues | 2 | 13.3% | 0.403 | 0.0% |
| metal → blues | 2 | 13.3% | 0.271 | 0.0% |
| disco → pop | 2 | 13.3% | -0.060 | 100.0% |
| pop → disco | 2 | 13.3% | -0.060 | 0.0% |
| blues → reggae | 2 | 13.3% | -0.170 | 100.0% |
| rock → hiphop | 2 | 13.3% | -0.290 | 100.0% |
| rock → reggae | 2 | 13.3% | -0.507 | 100.0% |
| pop → country | 2 | 13.3% | -0.532 | 50.0% |
| metal → rock | 1 | 6.7% | 0.852 | 0.0% |
| classical → jazz | 1 | 6.7% | 0.767 | 100.0% |
| disco → rock | 1 | 6.7% | 0.762 | 100.0% |
| pop → hiphop | 1 | 6.7% | 0.596 | 0.0% |
| hiphop → pop | 1 | 6.7% | 0.596 | 0.0% |
| blues → rock | 1 | 6.7% | 0.469 | 0.0% |
| blues → jazz | 1 | 6.7% | 0.403 | 0.0% |
| rock → country | 1 | 6.7% | 0.353 | 100.0% |
| country → rock | 1 | 6.7% | 0.353 | 0.0% |
| hiphop → disco | 1 | 6.7% | 0.086 | 0.0% |
| country → disco | 1 | 6.7% | -0.109 | 100.0% |
| hiphop → rock | 1 | 6.7% | -0.290 | 100.0% |
| reggae → disco | 1 | 6.7% | -0.352 | 0.0% |
| disco → reggae | 1 | 6.7% | -0.352 | 0.0% |
| rock → pop | 1 | 6.7% | -0.491 | 100.0% |
| reggae → rock | 1 | 6.7% | -0.507 | 100.0% |
| metal → reggae | 1 | 6.7% | -0.515 | 0.0% |

## Figures

- `matriu_confusio_i_similitud_acustica.png`: matriu de confusió del test al costat de la similitud cosinus entre perfils acústics.
- `perfils_acustics_confusions_principals.png`: per a les tres confusions més freqüents, medianes estandarditzades dels descriptors més discriminatoris del parell i dels errors del test.

## Interpretació i límits

Una similitud cosinus alta entre dos perfils i errors més a prop del perfil predit són evidència descriptiva que aquests gèneres comparteixen valors en aquests descriptors. No demostra causalitat: el CSV conté resums acústics de pistes completes, mentre que el classificador final treballa amb histogrames BoAW de MFCC per frames. La matriu també és sorollosa perquè el test té 15 pistes per gènere.

Les dades, el model i les prediccions originals no s'han modificat; aquesta anàlisi és només post-hoc.
