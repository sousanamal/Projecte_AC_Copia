# Escombrat · etapa 1 · Log-mel (40)

_Xifres calculades automàticament. La interpretació va al README (D8)._

- Què varia: **mida de finestra × solapament**; k fixa = **1000**; Random Forest (200 arbres).
- **Sense K-fold:** diccionari i classificador entrenats amb el train; accuracy mesurada a validation (150 pistes). Test no tocat.
- Configuracions provades: 12. **Millor:** fft=256, ov=75% → accuracy **0.727** (EE binomial ±0.036), macro F1 0.722.
- Soroll: amb 150 pistes, l'error estàndard és ≈ 3.6 punts. «Indistingible» vol dir |Δ| < 2·EE(Δ) (EE(Δ) = sqrt(EE_a² + EE_b²), orientatiu).
- Passen a l'etapa 2 les **5** primeres. Indistingibles del millor: 12 de 12.

| # | Configuració | Accuracy val (± EE) | Macro F1 | Train | Frames/pista | Segons | Δ vs millor (EE) | Veredicte | Etapa 2 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | fft=256, ov=75% | 0.727 ± 0.036 | 0.722 | 0.999 | 10336 | 52.1 | +0.0 (5.1) | millor | ✔ |
| 2 | fft=512, ov=75% | 0.693 ± 0.038 | 0.690 | 0.999 | 5168 | 33.4 | -3.3 (5.2) | indistingible del millor | ✔ |
| 3 | fft=256, ov=50% | 0.693 ± 0.038 | 0.688 | 0.999 | 5168 | 41.2 | -3.3 (5.2) | indistingible del millor | ✔ |
| 4 | fft=512, ov=50% | 0.693 ± 0.038 | 0.692 | 0.999 | 2584 | 28.8 | -3.3 (5.2) | indistingible del millor | ✔ |
| 5 | fft=1024, ov=50% | 0.693 ± 0.038 | 0.689 | 0.999 | 1292 | 27.9 | -3.3 (5.2) | indistingible del millor | ✔ |
| 6 | fft=256, ov=25% | 0.687 ± 0.038 | 0.682 | 0.999 | 3446 | 29.5 | -4.0 (5.3) | indistingible del millor |  |
| 7 | fft=128, ov=25% | 0.680 ± 0.038 | 0.671 | 0.999 | 6891 | 48.4 | -4.7 (5.3) | indistingible del millor |  |
| 8 | fft=128, ov=50% | 0.673 ± 0.038 | 0.655 | 0.999 | 10336 | 55.8 | -5.3 (5.3) | indistingible del millor |  |
| 9 | fft=128, ov=75% | 0.667 ± 0.038 | 0.657 | 0.999 | 20672 | 172.4 | -6.0 (5.3) | indistingible del millor |  |
| 10 | fft=1024, ov=25% | 0.667 ± 0.038 | 0.666 | 0.999 | 862 | 24.8 | -6.0 (5.3) | indistingible del millor |  |
| 11 | fft=1024, ov=75% | 0.660 ± 0.039 | 0.654 | 0.999 | 2584 | 25.8 | -6.7 (5.3) | indistingible del millor |  |
| 12 | fft=512, ov=25% | 0.653 ± 0.039 | 0.644 | 0.999 | 1723 | 26.2 | -7.3 (5.3) | indistingible del millor |  |

## Efecte de cada paràmetre (mitjana sobre l'altre)

- **n_fft (mida de finestra)**: 128 → 0.673, 256 → 0.702, 512 → 0.680, 1024 → 0.673 · rang 2.9 punts.
- **solapament**: 25% → 0.672, 50% → 0.688, 75% → 0.687 · rang 1.7 punts.
- Un rang per sota de ~7.3 punts és comparable amb el soroll: el paràmetre gairebé no importa.
- Correlació entre quantitat de frames per pista i accuracy (Spearman): +0.21; entre frames i temps: +0.96.

## Control de hop (mateix hop = mateix nombre de frames, finestra diferent)

| hop | Configuracions (accuracy) |
|---|---|
| 64 | fft=256, ov=75%: 0.727 · fft=128, ov=50%: 0.673 |
| 128 | fft=512, ov=75%: 0.693 · fft=256, ov=50%: 0.693 |
| 256 | fft=512, ov=50%: 0.693 · fft=1024, ov=75%: 0.660 |

Si finestres diferents amb el mateix hop rendeixen igual, el que importa és el nombre de frames, no la mida de finestra.

## Gràfiques

- `e1_01_heatmap.png`: accuracy de validation (± EE) de cada combinació.
- `e1_02_linies.png`: efecte de cada paràmetre amb l'altre fix.
- `e1_03_frames_temps.png`: accuracy i cost segons la quantitat de frames/descriptors.
- `e1_04_ranking.png`: rànquing amb el veredicte i les que passen a l'etapa 2.
