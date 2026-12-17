# Recomanador W4

El recomanador carrega el model final compartit des de `W4/Classificador final/` i no ajusta ni el K-Means ni el classificador. Només transforma les pistes de `train` per crear el catàleg de recomanacions; l'àudio d'entrada es transforma amb el mateix `StandardScaler` i K-Means guardats al model.

Des de l'arrel del repositori:

```powershell
python W4/Recomanador/recomanador.py prepare
python W4/Recomanador/recomanador.py recommend ruta\al\fitxer.wav
```

La configuració del model compartit (`mfcc`, `n_fft=1024`, solapament del 25%, `k=1000` i SVM-RBF) és a `recomanador.py`. Si el llindar del segon gènere encara no està ajustat amb validation, les recomanacions fan servir només el gènere top-1.

Les proves sintètiques del codi del recomanador es poden executar amb:

```powershell
pytest W4/Recomanador/main.py -q
```

Aquestes proves creen un artefacte temporal de prova i no utilitzen el test GTZAN.
