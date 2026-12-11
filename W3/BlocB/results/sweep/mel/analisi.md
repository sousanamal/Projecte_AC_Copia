# Anàlisi automàtica del clustering · Log-mel (40)

_Xifres calculades sobre train+validation (849 pistes) sense usar etiquetes per entrenar._

## Punts òptims trobats
- **Màxim Silhouette (mètrica interna):** K-Means amb **5 grups** (Silhouette=0.162, ARI=0.167, NMI=0.284, Puresa=0.325)
- **Màxim NMI (coincidència amb gèneres reals):** GMM amb **11 grups** (NMI=0.376, ARI=0.245, Puresa=0.466, Silhouette=0.147)

## Resultats per algorisme a G=10 (nombre real de gèneres)

| Algorisme | Silhouette | ARI | NMI | Puresa |
|---|---|---|---|---|
| K-Means | 0.156 | 0.232 | 0.360 | 0.439 |
| Aglomeratiu (Ward) | 0.126 | 0.199 | 0.354 | 0.403 |
| GMM | 0.147 | 0.209 | 0.357 | 0.412 |
