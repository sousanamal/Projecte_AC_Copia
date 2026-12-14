# Escombrat · etapa 1 · MFCC (20) · split artist

_Xifres calculades automàticament. La interpretació va al README (D8)._

- Què varia: **mida de finestra × solapament**; k fixa = **1000**; Random Forest (200 arbres).
- **Sense K-fold:** diccionari i classificador entrenats amb el train; accuracy mesurada a validation (45 pistes). Test no tocat.
- Configuracions provades: 12. **Millor:** fft=256, ov=75% → accuracy **0.711** (EE binomial ±0.068), macro F1 0.711.
- Soroll: amb 45 pistes, l'error estàndard és ≈ 6.8 punts. «Indistingible» vol dir |Δ| < 2·EE(Δ) (EE(Δ) = sqrt(EE_a² + EE_b²), orientatiu).
- Passen a l'etapa 2 les **5** primeres. Indistingibles del millor: 12 de 12.

| # | Configuració | Accuracy val (± EE) | Macro F1 | Train | Frames/pista | Segons | Δ vs millor (EE) | Veredicte | Etapa 2 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | fft=256, ov=75% | 0.711 ± 0.068 | 0.711 | 1.000 | 10332 | 13.0 | +0.0 (9.6) | millor | ✔ |
| 2 | fft=512, ov=50% | 0.667 ± 0.070 | 0.653 | 1.000 | 2583 | 12.7 | -4.4 (9.7) | indistingible del millor | ✔ |
| 3 | fft=1024, ov=50% | 0.667 ± 0.070 | 0.654 | 1.000 | 1291 | 11.9 | -4.4 (9.7) | indistingible del millor | ✔ |
| 4 | fft=512, ov=25% | 0.644 ± 0.071 | 0.635 | 1.000 | 1722 | 12.4 | -6.7 (9.8) | indistingible del millor | ✔ |
| 5 | fft=1024, ov=75% | 0.622 ± 0.072 | 0.608 | 1.000 | 2583 | 15.7 | -8.9 (9.9) | indistingible del millor | ✔ |
| 6 | fft=256, ov=50% | 0.600 ± 0.073 | 0.600 | 1.000 | 5166 | 12.4 | -11.1 (9.9) | indistingible del millor |  |
| 7 | fft=1024, ov=25% | 0.600 ± 0.073 | 0.586 | 1.000 | 861 | 10.8 | -11.1 (9.9) | indistingible del millor |  |
| 8 | fft=512, ov=75% | 0.600 ± 0.073 | 0.600 | 1.000 | 5166 | 12.4 | -11.1 (9.9) | indistingible del millor |  |
| 9 | fft=128, ov=75% | 0.578 ± 0.074 | 0.582 | 1.000 | 20663 | 17.1 | -13.3 (10.0) | indistingible del millor |  |
| 10 | fft=128, ov=50% | 0.578 ± 0.074 | 0.580 | 1.000 | 10332 | 13.4 | -13.3 (10.0) | indistingible del millor |  |
| 11 | fft=256, ov=25% | 0.533 ± 0.074 | 0.533 | 1.000 | 3444 | 13.0 | -17.8 (10.0) | indistingible del millor |  |
| 12 | fft=128, ov=25% | 0.533 ± 0.074 | 0.536 | 1.000 | 6888 | 24.5 | -17.8 (10.0) | indistingible del millor |  |

## Efecte de cada paràmetre (mitjana sobre l'altre)

- **n_fft (mida de finestra)**: 128 → 0.563, 256 → 0.615, 512 → 0.637, 1024 → 0.630 · rang 7.4 punts.
- **solapament**: 25% → 0.578, 50% → 0.628, 75% → 0.628 · rang 5.0 punts.
- Un rang per sota de ~13.5 punts és comparable amb el soroll: el paràmetre gairebé no importa.
- Correlació entre quantitat de frames per pista i accuracy (Spearman): -0.37; entre frames i temps: +0.69.

## Control de hop (mateix hop = mateix nombre de frames, finestra diferent)

| hop | Configuracions (accuracy) |
|---|---|
| 64 | fft=256, ov=75%: 0.711 · fft=128, ov=50%: 0.578 |
| 128 | fft=256, ov=50%: 0.600 · fft=512, ov=75%: 0.600 |
| 256 | fft=512, ov=50%: 0.667 · fft=1024, ov=75%: 0.622 |

Si finestres diferents amb el mateix hop rendeixen igual, el que importa és el nombre de frames, no la mida de finestra.

## Gràfiques

- `e1_01_heatmap.png`: accuracy de validation (± EE) de cada combinació.
- `e1_02_linies.png`: efecte de cada paràmetre amb l'altre fix.
- `e1_03_frames_temps.png`: accuracy i cost segons la quantitat de frames/descriptors.
- `e1_04_ranking.png`: rànquing amb el veredicte i les que passen a l'etapa 2.
