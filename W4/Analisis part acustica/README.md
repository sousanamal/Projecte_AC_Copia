# Anàlisi acústica de les confusions W4

Anàlisi post-hoc de les prediccions del test final SVM-RBF. Compara la matriu
de confusió de test amb la similitud cosinus entre perfils de gènere calculats
amb `W4/features_30_sec.csv`, i mostra els perfils acústics dels errors més
freqüents.

Des de l'arrel del repositori:

```powershell
python "W4/Analisis part acustica/analitzar_confusions_acustiques.py"
```

Els resultats es desen en aquesta carpeta: informe, dos gràfics i un CSV resum
de les parelles real→predicció. No s'entrena ni s'avalua de nou el classificador.

La similitud és descriptiva, no causal: el CSV conté característiques agregades
de les pistes, mentre que el model final classifica histogrames BoAW de MFCC
per frames. El test té 15 pistes per gènere, per tant les freqüències de
confusió s'han d'interpretar amb cautela.
