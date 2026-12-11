# Anàlisi automàtica del clustering · Imatge · SIFT dens (128)

_Xifres calculades sobre train+validation (849 pistes) sense usar etiquetes per entrenar._

## Punts òptims trobats
- **Màxim Silhouette (mètrica interna):** K-Means amb **5 grups** (Silhouette=0.144, ARI=0.181, NMI=0.279, Puresa=0.355)
- **Màxim NMI (coincidència amb gèneres reals):** GMM amb **13 grups** (NMI=0.339, ARI=0.199, Puresa=0.444, Silhouette=0.125)

## Resultats per algorisme a G=10 (nombre real de gèneres)

| Algorisme | Silhouette | ARI | NMI | Puresa |
|---|---|---|---|---|
| K-Means | 0.130 | 0.193 | 0.322 | 0.415 |
| Aglomeratiu (Ward) | 0.104 | 0.160 | 0.281 | 0.382 |
| GMM | 0.125 | 0.207 | 0.329 | 0.417 |
