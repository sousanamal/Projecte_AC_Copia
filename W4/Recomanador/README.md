# Recomanador W4

El recomanador carrega el bundle SVM-RBF desat a `W4/Classificador final/`.
No torna a ajustar el `StandardScaler`, el K-Means ni el classificador. Només
transforma les pistes de `train` per preparar el catàleg; una cançó d'entrada
es transforma amb el mateix pipeline i el model guardat en prediu el gènere i
les probabilitats abans de generar recomanacions.

## Ordres

Des de l'arrel del repositori:

```powershell
python W4/Recomanador/main.py info
python W4/Recomanador/main.py prepare
python W4/Recomanador/main.py validate
python W4/Recomanador/main.py recommend data\genres_original\blues\blues.00000.wav
python W4/Recomanador/main.py evaluate
python W4/Recomanador/visualitza_resultats.py
```

`validate` ajusta els paràmetres del recomanador només amb validation i desa
resultats sota `W4/Recomanador/results/`. En aquesta execució, però, el bundle
compartit del classificador s'ha entrenat amb train+validation. Per tant, les
mètriques de `validate` són in-sample per al classificador i no són una
estimació independent de la seva generalització.

`evaluate` puntua les recomanacions amb les etiquetes del test, però no
reentrena el classificador. El test d'acceptació del classificador final es fa
separadament amb `W4/test/evaluate_final.py`; no cal repetir aquesta avaluació
per mesurar el recomanador. `evaluate` també consumeix el split de test, així
que executa'l només quan vulguis mesurar el recomanador sobre aquest split.

## Resultats de l'última execució

Amb el model SVM-RBF desat (`C=100`, `gamma_f=0.03`), la configuració del
recomanador seleccionada és `T=0.05`, `alpha=0.0`, mètrica cosinus i
normalització `sqrt`. A l'avaluació de 150 consultes de test:

- Top-1 accuracy: 0.713; el gènere real apareix entre els seleccionats en 0.860.
- Precisió i NDCG: 0.713; la baseline KNN sense classificador obté 0.552 i 0.569.
- Confiança màxima mitjana del classificador: 0.699.
- L'avaluació del classificador sobre test, executada separadament, va donar
  accuracy 0.700 i Macro-F1 0.704.

Els resultats detallats de l'avaluació del recomanador són a
`results/test_variants_8ad3a8ab20.csv` i `results/test_classificador_8ad3a8ab20.json`.
La validació in-sample i la graella de paràmetres són als fitxers `validacio_*`
amb el mateix fingerprint.

El gràfic `results/visualitzacio_resultats_test_8ad3a8ab20.png` resumeix la
comparació del sistema amb la baseline, la precisió per gènere i el compromís
entre NDCG i diversitat quan varia `alpha`. Es genera a partir dels CSV existents
i no torna a executar l'avaluació del test.

## Proves automatitzades

```powershell
pytest W4/Recomanador/tests -q
```

Les proves cobreixen configuració, separació train/validation/test, absència de
fuites, probabilitats, càlcul de similitud i ranking, errors d'àudio, validació
del recomanador i CLI. La majoria utilitzen àudio sintètic i un bundle temporal
perquè siguin reproduïbles. Una prova d'integració addicional carrega el model
final real, comprova que prediu probabilitats per a una pista GTZAN de train i
que no intenta entrenar res; s'omet si falten el bundle o les dades.

## Estructura

- `recomanador.py`: configuració, càrrega del model guardat, catàleg i lògica de recomanació.
- `main.py`: CLI; delega en les ordres del recomanador.
- `avaluacio.py`: ajust a validation i mètriques de qualitat de les recomanacions.
- `visualitza_resultats.py`: genera el gràfic resum a partir dels resultats desats.
- `tests/test_recomanador.py`: proves automatitzades.

La configuració actual afegeix el segon gènere quan la seva probabilitat arriba
a `T=0.05`; com que `alpha=0.0`, la puntuació de recomanació no combina la
similitud acústica amb la probabilitat de gènere.
