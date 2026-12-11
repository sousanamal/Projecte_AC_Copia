# Anàlisi automàtica del clustering · MFCC (20)

_Xifres calculades sobre train+validation (849 pistes) sense usar etiquetes per entrenar._

## Punts òptims trobats
- **Màxim Silhouette (mètrica interna):** GMM amb **5 grups** (Silhouette=0.221, ARI=0.156, NMI=0.263, Puresa=0.330)
- **Màxim NMI (coincidència amb gèneres reals):** K-Means amb **20 grups** (NMI=0.425, ARI=0.232, Puresa=0.532, Silhouette=0.167)

## Resultats per algorisme a G=10 (nombre real de gèneres)

| Algorisme | Silhouette | ARI | NMI | Puresa |
|---|---|---|---|---|
| K-Means | 0.144 | 0.236 | 0.360 | 0.436 |
| Aglomeratiu (Ward) | 0.131 | 0.208 | 0.370 | 0.431 |
| GMM | 0.135 | 0.231 | 0.353 | 0.432 |
