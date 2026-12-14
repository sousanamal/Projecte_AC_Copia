# Anàlisi automàtica del clustering · Log-mel (40)

_Xifres calculades sobre train+validation (849 pistes) sense usar etiquetes per entrenar._

## Punts òptims trobats
- **Màxim Silhouette (mètrica interna):** K-Means amb **24 grups** (Silhouette=0.168, ARI=0.166, NMI=0.400, Puresa=0.524)
- **Màxim ARI (coincidència corregida per atzar):** K-Means amb **11 grups** (ARI=0.233, NMI=0.366, Puresa=0.461, Silhouette=0.148)

## Resultats per algorisme a G=10 (nombre real de gèneres)

| Algorisme | Silhouette | ARI | NMI | Puresa |
|---|---|---|---|---|
| K-Means | 0.156 | 0.232 | 0.360 | 0.439 |
| Aglomeratiu (Ward) | 0.126 | 0.199 | 0.354 | 0.403 |
| GMM | 0.131 | 0.167 | 0.331 | 0.391 |
| Espectral | 0.150 | 0.195 | 0.350 | 0.400 |
