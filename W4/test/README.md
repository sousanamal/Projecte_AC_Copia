# W4 · Avaluació final (`W4/test/`)

L'avaluador final carrega el bundle train+validation generat a `W4/Classificador final/`,
sense ajustar cap transformació ni classificador. Avalua una vegada el test GTZAN i
compara, només com a referència OOD, la mostra FMA equilibrada de 300 pistes.

Des de l'arrel del repositori, executeu **una sola vegada**:

```powershell
python W4/test/evaluate_final.py
```

L'execució crea `results/metrics/model_final_execucio.json` i no permet tornar a
avaluar el mateix bundle. Si el model final canvia, els resultats de l'artefacte
anterior es conserven amb un sufix d'empremta SHA. Desa mètriques, prediccions,
matrius, figures i informe sota `W4/test/results/`. L'informe identifica les parelles de gèneres més confoses;
les probabilitats permeten consultar confiança i Top-1/2/3. FMA és només una
comparació externa, no forma part de la selecció ni del test GTZAN.

`run_test.py`, `analysis.py` i els fitxers de resultats previs corresponen a
l'experiment anterior, amb un protocol d'entrenament diferent. No són els resultats
del bundle compartit d'aquesta avaluació.

La primera avaluació corresponia al bundle anterior (`C=10`, `gamma_f=0.1`);
la CV posterior ha seleccionat `C=100`, `gamma_f=0.03`. En executar l'avaluació
del bundle nou, els resultats anteriors es conserven arxivats i els noms
`model_final_*` identifiquen sempre l'última execució.
