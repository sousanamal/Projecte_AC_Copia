# Anàlisi automàtica del split per artista (FMA)

_Xifres calculades automàticament; la interpretació va al README (D12)._

- Pistes: 3000 · artistes: 932 · pistes/artista: mediana 1, màxim 68 (The Impossebulls) · artistes amb 1 sola pista: 491
- Artistes amb pistes a més d'un gènere: 7 (es mantenen junts; cada pista conserva el seu gènere)
- Llavor: 42 · fonts: només metadades (--no-audio-check)

## Conjunts (objectiu 70 / 15 / 15)

| Conjunt | Pistes | % pistes | Objectiu | Artistes | hiphop | pop | rock |
|---|---|---|---|---|---|---|---|
| train | 2100 | 70.0% | 70% | 652 | 700 | 700 | 700 |
| val | 450 | 15.0% | 15% | 139 | 150 | 150 | 150 |
| test | 450 | 15.0% | 15% | 141 | 150 | 150 | 150 |

- Desviació màxima respecte a l'objectiu: 0.00 punts percentuals.
- **Fuga per artista (train/val/test): 0 artistes compartits** (comprovat amb una asserció).

## K-fold (5) sobre train+validation, agrupat per artista

| Fold | Train | Val | Artistes val | val hiphop | val pop | val rock |
|---|---|---|---|---|---|---|
| 0 | 2040 | 510 | 158 | 170 | 170 | 170 |
| 1 | 2040 | 510 | 159 | 170 | 170 | 170 |
| 2 | 2040 | 510 | 158 | 170 | 170 | 170 |
| 3 | 2040 | 510 | 158 | 170 | 170 | 170 |
| 4 | 2040 | 510 | 158 | 170 | 170 | 170 |
- Cap artista és alhora al train i a la validació de cap fold (comprovat); el test no hi entra.

## Per què cal: split aleatori per pistes (mateixes fraccions)

- Amb un split aleatori estratificat per gènere, **80.9%** de les pistes de validation i **78.9%** de les de test tenen un artista que també és a train. Amb el split per artista: **0%**.

## Limitacions

- L'agrupament és pel **nom** d'artista del CSV: col·laboracions («A & B», «A feat. B») i àlies diferents d'una mateixa persona compten com a artistes diferents i poden fer una fuga residual.
- Els artistes molt grans (fins a 68 pistes) no es poden dividir: la proporció de gèneres és exacta només perquè hi ha molts artistes petits que ho compensen.
- El split fixa el test per sempre: no s'ha de refer (`--force`) un cop mirat el test.
