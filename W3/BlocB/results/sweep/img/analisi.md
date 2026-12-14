# Anàlisi automàtica del clustering · Imatge · SIFT dens (128)

_Xifres calculades sobre train+validation (849 pistes) sense usar etiquetes per entrenar._

## Punts òptims trobats
- **Màxim Silhouette (mètrica interna):** K-Means amb **5 grups** (Silhouette=0.144, ARI=0.181, NMI=0.279, Puresa=0.355)
- **Màxim ARI (coincidència corregida per atzar):** K-Means amb **6 grups** (ARI=0.200, NMI=0.318, Puresa=0.388, Silhouette=0.144)

## Resultats per algorisme a G=10 (nombre real de gèneres)

| Algorisme | Silhouette | ARI | NMI | Puresa |
|---|---|---|---|---|
| K-Means | 0.130 | 0.193 | 0.322 | 0.415 |
| Aglomeratiu (Ward) | 0.104 | 0.160 | 0.281 | 0.382 |
| GMM | 0.112 | 0.158 | 0.316 | 0.396 |
| Espectral | 0.105 | 0.186 | 0.342 | 0.425 |
