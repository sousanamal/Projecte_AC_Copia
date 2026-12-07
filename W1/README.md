# W1 · Neteja i baseline

Primera versió del pipeline: neteja automàtica del dataset, MFCC (20), diccionari K-Means (k=10),
histogrames BoAW i Random Forest amb partició 80/20.

```bash
# des de l'arrel del repositori, després de baixar les dades
python W1/main.py
```

- `boaw_pipeline.py`: tota la lògica (neteja, MFCC, BoAW, classificació, avaluació).
- `main.py`: punt d'entrada (estudi preliminar + experiment complet).
- Genera `W1/cache/matriu_confusio.png` i `W1/cache/gtzan_mfcc.pkl` (no es pugen).
- Decisions D1 i D2 al [README principal](../README.md).
