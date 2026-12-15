# Classificador final (W4)

Experiment independent per comparar SVM-RBF, Random Forest i regressió logística
amb la configuració final MFCC: `n_fft=1024`, solapament del 25% (`hop=768`) i
`k=1000`. No modifica el recomanador ni els experiments de setmanes anteriors.

## Execució

Des de l'arrel del repositori:

```powershell
python "W4/Classificador final/experiment.py"
```

El codi reutilitza la preparació BoAW i els folds de `W3/BlocA`. Avalua només
els folds de train+validation; **no carrega prediccions del test ni executa
l'avaluació final**. Les característiques d'aquesta configuració ja es poden
reutilitzar des de la memòria cau de W3.

## Graelles

- **SVM-RBF:** `C ∈ {1, 10, 100}` i `gamma = f/k`, amb `f ∈ {0.03, 0.1, 0.3, 1}`.
- **Random Forest:** 300 arbres; `max_features ∈ {sqrt, 0.1, 0.3}` i
  `min_samples_leaf ∈ {1, 3, 5}`.
- **Regressió logística:** `C ∈ {0.001, 0.01, 0.1, 1, 10, 100}`.

El guanyador es tria per accuracy mitjana dels cinc folds; els desempats es
resolen amb macro-F1 i després amb menor variabilitat. La comparació de molts
hiperparàmetres sobre els mateixos folds fa que l'accuracy del guanyador sigui
lleugerament optimista. No s'ha fet servir el test per seleccionar-lo.

## Fitxers generats

Els resultats s'escriuen a `results/`: cerca i comparació de models, mètriques
OOF del millor, matriu de confusió, mètriques per gènere, parelles de gèneres
confoses, gràfic de calibratge i informe resum. Les mesures de confiança inclouen
Top-2/Top-3, confiança en encerts/errors, ECE i Brier. Per a SVM les
probabilitats es calibren dins de cada fold, només amb les dades d'entrenament
d'aquell fold. La robustesa es resumeix amb la dispersió i rang d'accuracy i
macro-F1 entre folds, i una comparació aparellada dels dos millors models.
