# Escombrat · etapa 1 · MFCC (20) · split random

_Xifres calculades automàticament. La interpretació va al README (D8)._

- Què varia: **mida de finestra × solapament**; k fixa = **1000**; Random Forest (200 arbres).
- **Sense K-fold:** diccionari i classificador entrenats amb el train; accuracy mesurada a validation (45 pistes). Test no tocat.
- Configuracions provades: 12. **Millor:** fft=256, ov=25% → accuracy **0.644** (EE binomial ±0.071), macro F1 0.634.
- Soroll: amb 45 pistes, l'error estàndard és ≈ 7.1 punts. «Indistingible» vol dir |Δ| < 2·EE(Δ) (EE(Δ) = sqrt(EE_a² + EE_b²), orientatiu).
- Passen a l'etapa 2 les **5** primeres. Indistingibles del millor: 12 de 12.

| # | Configuració | Accuracy val (± EE) | Macro F1 | Train | Frames/pista | Segons | Δ vs millor (EE) | Veredicte | Etapa 2 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | fft=256, ov=25% | 0.644 ± 0.071 | 0.634 | 1.000 | 3444 | 14.1 | +0.0 (10.1) | millor | ✔ |
| 2 | fft=512, ov=25% | 0.644 ± 0.071 | 0.632 | 1.000 | 1722 | 13.3 | +0.0 (10.1) | indistingible del millor | ✔ |
| 3 | fft=512, ov=75% | 0.644 ± 0.071 | 0.639 | 1.000 | 5166 | 13.6 | +0.0 (10.1) | indistingible del millor | ✔ |
| 4 | fft=256, ov=50% | 0.622 ± 0.072 | 0.612 | 1.000 | 5166 | 14.6 | -2.2 (10.2) | indistingible del millor | ✔ |
| 5 | fft=128, ov=75% | 0.600 ± 0.073 | 0.585 | 1.000 | 20663 | 16.5 | -4.4 (10.2) | indistingible del millor | ✔ |
| 6 | fft=128, ov=50% | 0.600 ± 0.073 | 0.591 | 1.000 | 10332 | 20.7 | -4.4 (10.2) | indistingible del millor |  |
| 7 | fft=128, ov=25% | 0.600 ± 0.073 | 0.585 | 1.000 | 6888 | 14.1 | -4.4 (10.2) | indistingible del millor |  |
| 8 | fft=256, ov=75% | 0.600 ± 0.073 | 0.585 | 1.000 | 10332 | 15.3 | -4.4 (10.2) | indistingible del millor |  |
| 9 | fft=1024, ov=75% | 0.600 ± 0.073 | 0.585 | 1.000 | 2583 | 13.3 | -4.4 (10.2) | indistingible del millor |  |
| 10 | fft=512, ov=50% | 0.578 ± 0.074 | 0.564 | 1.000 | 2583 | 12.6 | -6.7 (10.3) | indistingible del millor |  |
| 11 | fft=1024, ov=25% | 0.578 ± 0.074 | 0.553 | 1.000 | 861 | 11.4 | -6.7 (10.3) | indistingible del millor |  |
| 12 | fft=1024, ov=50% | 0.578 ± 0.074 | 0.554 | 1.000 | 1291 | 12.9 | -6.7 (10.3) | indistingible del millor |  |

## Efecte de cada paràmetre (mitjana sobre l'altre)

- **n_fft (mida de finestra)**: 128 → 0.600, 256 → 0.622, 512 → 0.622, 1024 → 0.585 · rang 3.7 punts.
- **solapament**: 25% → 0.617, 50% → 0.594, 75% → 0.611 · rang 2.2 punts.
- Un rang per sota de ~14.3 punts és comparable amb el soroll: el paràmetre gairebé no importa.
- Correlació entre quantitat de frames per pista i accuracy (Spearman): +0.27; entre frames i temps: +0.91.

## Control de hop (mateix hop = mateix nombre de frames, finestra diferent)

| hop | Configuracions (accuracy) |
|---|---|
| 64 | fft=128, ov=50%: 0.600 · fft=256, ov=75%: 0.600 |
| 128 | fft=512, ov=75%: 0.644 · fft=256, ov=50%: 0.622 |
| 256 | fft=1024, ov=75%: 0.600 · fft=512, ov=50%: 0.578 |

Si finestres diferents amb el mateix hop rendeixen igual, el que importa és el nombre de frames, no la mida de finestra.

## Gràfiques

- `e1_01_heatmap.png`: accuracy de validation (± EE) de cada combinació.
- `e1_02_linies.png`: efecte de cada paràmetre amb l'altre fix.
- `e1_03_frames_temps.png`: accuracy i cost segons la quantitat de frames/descriptors.
- `e1_04_ranking.png`: rànquing amb el veredicte i les que passen a l'etapa 2.
