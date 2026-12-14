# Anàlisi automàtica del clustering · MFCC (20)

_Xifres calculades sobre train+validation (849 pistes) sense usar etiquetes per entrenar._

## Punts òptims trobats
- **Màxim Silhouette (mètrica interna):** K-Means amb **5 grups** (Silhouette=0.216, ARI=0.166, NMI=0.273, Puresa=0.338)
- **Màxim ARI (coincidència corregida per atzar):** K-Means amb **10 grups** (ARI=0.236, NMI=0.360, Puresa=0.436, Silhouette=0.144)

## Resultats per algorisme a G=10 (nombre real de gèneres)

| Algorisme | Silhouette | ARI | NMI | Puresa |
|---|---|---|---|---|
| K-Means | 0.144 | 0.236 | 0.360 | 0.436 |
| Aglomeratiu (Ward) | 0.131 | 0.208 | 0.370 | 0.431 |
| GMM | 0.131 | 0.207 | 0.376 | 0.428 |
| Espectral | 0.131 | 0.187 | 0.385 | 0.432 |
