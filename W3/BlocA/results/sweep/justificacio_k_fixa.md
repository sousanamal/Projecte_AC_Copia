# Per què k fixa = 1000 a l'etapa 1 de l'escombrat

_Calculat automàticament amb `justifica_k_fixa.py` sobre l'escombrat anterior amb la graella completa (`results/anterior_graella_completa/sweep/`, 5 folds, Random Forest de 200 arbres)._

Per a cada k candidata: pèrdua respecte a la millor k de cada finestra, si ordena les finestres igual (Spearman), i si la millor finestra real queda dins del top 5 (que és el que passa a l'etapa 2).

## MFCC (20)

Millor finestra «real» (cada finestra amb la seva millor k): **256/50%**.

| k candidata | Pèrdua mitjana vs. millor k de cada finestra | Pèrdua màx. | Spearman amb el rànquing real | Posició de la millor finestra real | Al top 5? | Pèrdua aparellada de la millor finestra (EE) | Cost relatiu |
|---|---|---|---|---|---|---|---|
| 200 | 3.3 pts | 4.6 pts | -0.14 | 4/6 | sí | +4.6 (1.2) supera el soroll | ×0.2 |
| 500 | 1.5 pts | 4.2 pts | -0.43 | 6/6 | no | +4.2 (0.8) supera el soroll | ×0.5 |
| 1000 ← | 0.5 pts | 1.1 pts | +0.83 | 1/6 | sí | -0.0 (0.0) dins del soroll | ×1.0 |
| 2000 | 0.4 pts | 1.8 pts | +0.43 | 5/6 | sí | +1.8 (1.0) dins del soroll | ×2.0 |

## Log-mel (40)

Millor finestra «real» (cada finestra amb la seva millor k): **1024/75%**.

| k candidata | Pèrdua mitjana vs. millor k de cada finestra | Pèrdua màx. | Spearman amb el rànquing real | Posició de la millor finestra real | Al top 5? | Pèrdua aparellada de la millor finestra (EE) | Cost relatiu |
|---|---|---|---|---|---|---|---|
| 200 | 2.3 pts | 3.1 pts | -0.09 | 5/6 | sí | +3.1 (0.9) supera el soroll | ×0.2 |
| 500 | 1.0 pts | 1.6 pts | +0.43 | 4/6 | sí | +1.6 (1.0) dins del soroll | ×0.5 |
| 1000 ← | 0.5 pts | 1.5 pts | +0.83 | 1/6 | sí | -0.0 (0.0) dins del soroll | ×1.0 |
| 2000 | 0.7 pts | 1.9 pts | +0.64 | 1/6 | sí | +0.2 (0.8) dins del soroll | ×2.0 |

## Imatge · SIFT dens (128) (antic: sense finestra, només k)

| k | Accuracy ± std |
|---|---|
| 50 | 0.505 ± 0.034 |
| 100 | 0.515 ± 0.023 |
| 200 | 0.550 ± 0.050 |
| 300 | 0.565 ± 0.016 |
| 500 | 0.570 ± 0.040 |
| 1000 | 0.569 ± 0.039 |

## Resum per k candidata (totes les característiques amb finestra)

| k | La millor finestra real queda al top 5 | Pèrdua mitjana | Pèrdua màx. | Spearman mitjà | Cost relatiu (∝ k) |
|---|---|---|---|---|---|
| 200 | 2/2 | 2.8 pts | 4.6 pts | -0.11 | ×0.2 |
| 500 | 1/2 | 1.2 pts | 4.2 pts | +0.00 | ×0.5 |
| 1000 ← K_FIX | 2/2 | 0.5 pts | 1.5 pts | +0.83 | ×1.0 |
| 2000 | 2/2 | 0.5 pts | 1.9 pts | +0.53 | ×2.0 |

## Conclusió (automàtica)

- Criteri: la k **més petita** (més barata) amb la qual la millor finestra real queda dins del top 5 a totes les característiques i la pèrdua mitjana és < 1 punt (≈ soroll del K-fold).
- k mínima que compleix el criteri amb aquestes dades: **1000**. K_FIX a `src/config.py`: **1000** → compleix el criteri.
- Les k petites (≤ 200) perden més d'1 punt de mitjana i desordenen les finestres: la comparació de l'etapa 1 quedaria esbiaixada.
- Nota: el rànquing «real» es defineix amb la millor k de cada finestra, de manera que les k que sovint són l'òptim (1000-2000) hi surten afavorides. És just la propietat que volem: una k fixa propera a l'òptim de cada finestra.
- Com que el rànquing amb k fixa no coincideix mai del tot amb el real (interacció k × finestra), a l'etapa 2 no hi passa només la millor finestra sinó les **5** millors.
