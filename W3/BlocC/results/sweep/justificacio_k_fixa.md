# Per què k fixa = 1000 a l'etapa 1 de l'escombrat

_Calculat automàticament amb `justifica_k_fixa.py` sobre l'escombrat anterior amb la graella completa (`results/anterior_graella_completa/sweep/`, 5 folds, Random Forest de 200 arbres)._

Per a cada k candidata: pèrdua respecte a la millor k de cada finestra, si ordena les finestres igual (Spearman), i si la millor finestra real queda dins del top 5 (que és el que passa a l'etapa 2).

## MFCC (20)

Millor finestra «real» (cada finestra amb la seva millor k): **512/75%**.

| k candidata | Pèrdua mitjana vs. millor k de cada finestra | Pèrdua màx. | Spearman amb el rànquing real | Posició de la millor finestra real | Al top 5? | Pèrdua aparellada de la millor finestra (EE) | Cost relatiu |
|---|---|---|---|---|---|---|---|
| 200 | 1.1 pts | 1.8 pts | +0.49 | 4/6 | sí | +1.8 (0.8) supera el soroll | ×0.2 |
| 500 | 0.8 pts | 1.4 pts | +0.77 | 1/6 | sí | +0.9 (0.4) supera el soroll | ×0.5 |
| 1000 ← | 0.5 pts | 0.9 pts | +0.83 | 2/6 | sí | +0.5 (0.5) dins del soroll | ×1.0 |
| 2000 | 0.1 pts | 0.4 pts | +0.94 | 1/6 | sí | -0.0 (0.0) dins del soroll | ×2.0 |

## Log-mel (40)

Millor finestra «real» (cada finestra amb la seva millor k): **1024/75%**.

| k candidata | Pèrdua mitjana vs. millor k de cada finestra | Pèrdua màx. | Spearman amb el rànquing real | Posició de la millor finestra real | Al top 5? | Pèrdua aparellada de la millor finestra (EE) | Cost relatiu |
|---|---|---|---|---|---|---|---|
| 200 | 0.7 pts | 1.4 pts | -0.03 | 6/6 | no | +1.4 (0.3) supera el soroll | ×0.2 |
| 500 | 0.3 pts | 1.1 pts | +0.77 | 3/6 | sí | +0.4 (0.6) dins del soroll | ×0.5 |
| 1000 ← | 0.2 pts | 0.6 pts | +0.83 | 3/6 | sí | +0.5 (0.3) supera el soroll | ×1.0 |
| 2000 | 0.2 pts | 0.4 pts | +0.71 | 1/6 | sí | -0.0 (0.0) dins del soroll | ×2.0 |

## Resum per k candidata (totes les característiques amb finestra)

| k | La millor finestra real queda al top 5 | Pèrdua mitjana | Pèrdua màx. | Spearman mitjà | Cost relatiu (∝ k) |
|---|---|---|---|---|---|
| 200 | 1/2 | 0.9 pts | 1.8 pts | +0.23 | ×0.2 |
| 500 | 2/2 | 0.6 pts | 1.4 pts | +0.77 | ×0.5 |
| 1000 ← K_FIX | 2/2 | 0.4 pts | 0.9 pts | +0.83 | ×1.0 |
| 2000 | 2/2 | 0.1 pts | 0.4 pts | +0.83 | ×2.0 |

## Conclusió (automàtica)

- Criteri: la k **més petita** (més barata) amb la qual la millor finestra real queda dins del top 5 a totes les característiques i la pèrdua mitjana és < 1 punt (≈ soroll del K-fold).
- k mínima que compleix el criteri amb aquestes dades: **500**. K_FIX a `src/config.py`: **1000** → compleix el criteri. Aquí n'hi hauria prou amb 500 (més barata); es manté 1000 perquè els blocs A i C facin servir el mateix protocol i perquè a GTZAN-MFCC una k menor deixava la millor finestra fora del top.
- Les k petites (≤ 200) perden més d'1 punt de mitjana i desordenen les finestres: la comparació de l'etapa 1 quedaria esbiaixada.
- Nota: el rànquing «real» es defineix amb la millor k de cada finestra, de manera que les k que sovint són l'òptim (1000-2000) hi surten afavorides. És just la propietat que volem: una k fixa propera a l'òptim de cada finestra.
- Com que el rànquing amb k fixa no coincideix mai del tot amb el real (interacció k × finestra), a l'etapa 2 no hi passa només la millor finestra sinó les **5** millors.
