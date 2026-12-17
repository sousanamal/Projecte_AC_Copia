# Classificador final (W4)

Experiment independent per comparar SVM-RBF, Random Forest i regressió logística
amb MFCC, `n_fft=1024`, solapament del 25% (`hop=768`) i `k=1000`.

## Execució

Des de l'arrel del repositori:

```powershell
python "W4/Classificador final/experiment.py" --complete-existing
```

El mode `--complete-existing` reutilitza la cerca i els CSV CV presents,
genera els gràfics que falten i reentrena el bundle complet amb train+validation.
No carrega ni avalua el test. Sense aquesta opció, executa novament la CV.

## Graelles i selecció

- **SVM-RBF:** `C ∈ {1, 10, 100}` i `gamma = gamma_f/k`, amb
  `gamma_f ∈ {0.03, 0.1, 0.3, 1}`.
- **Random Forest:** 300 arbres; `max_features ∈ {sqrt, 0.1, 0.3}` i
  `min_samples_leaf ∈ {1, 3, 5}`.
- **Regressió logística:** `C ∈ {0.001, 0.01, 0.1, 1, 10, 100}`.

SVM-RBF és la família final triada pel projecte. La millor configuració de la
graella SVM és `C=10`, `gamma_f=0.1` (`gamma=0.0001`). La regressió logística
té una accuracy CV lleugerament superior (`0.7256` vs. `0.7232`), així que la
tria de SVM és una decisió explícita del projecte, no una afirmació que guanyés
la comparació global. La cerca múltiple sobre els mateixos folds pot fer que
les mètriques CV siguin lleugerament optimistes; el test no s'ha fet servir per
seleccionar el model.

## Resultats i artefacte

Els resultats s'escriuen a `results/`: cerca i comparació de models, mètriques
OOF, matriu de confusió, mètriques per gènere, parelles de gèneres confoses,
gràfics d'ajustament, comparativa i estabilitat entre folds. Les mesures de
confiança inclouen Top-2/Top-3, confiança en encerts/errors, ECE i Brier.
Per a SVM les probabilitats es calibren dins de cada fold, només amb les dades
d'entrenament d'aquell fold.

`model_final_mfcc_fft1024_hop768_k1000.joblib` conté l'escalador de frames,
K-Means, classificador probabilístic, gèneres i configuració entrenats amb
train+validation. L'avaluació i el recomanador el carreguen sense reentrenar-lo.
