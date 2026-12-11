# Comparació de preprocessament d'histogrames per al clustering (G=10)

| Característica | Preprocessament | Algorisme | Silhouette | ARI | NMI | Puresa |
|---|---|---|---|---|---|---|
| MFCC (20) | Arrel quadrada (Hellinger) | K-Means | 0.078 | 0.256 | 0.372 | 0.459 |
| Log-mel (40) | Arrel quadrada (Hellinger) | K-Means | 0.075 | 0.239 | 0.370 | 0.446 |
| MFCC (20) | Hellinger + PCA (30D) | Ward | 0.131 | 0.208 | 0.370 | 0.431 |
| MFCC (20) | Histograma directe (L2) | K-Means | 0.050 | 0.230 | 0.363 | 0.446 |
| Log-mel (40) | Arrel quadrada (Hellinger) | Ward | 0.054 | 0.213 | 0.360 | 0.413 |
| MFCC (20) | Hellinger + PCA (30D) | K-Means | 0.144 | 0.236 | 0.360 | 0.436 |
| Log-mel (40) | Hellinger + PCA (30D) | K-Means | 0.156 | 0.232 | 0.360 | 0.439 |
| MFCC (20) | Histograma directe (L2) | Ward | 0.041 | 0.209 | 0.358 | 0.409 |
| Log-mel (40) | Hellinger + PCA (30D) | Ward | 0.126 | 0.199 | 0.354 | 0.403 |
| MFCC (20) | Arrel quadrada (Hellinger) | Ward | 0.075 | 0.178 | 0.349 | 0.410 |
| Log-mel (40) | Histograma directe (L2) | Ward | 0.029 | 0.166 | 0.324 | 0.380 |
| Imatge · SIFT dens (128) | Hellinger + PCA (30D) | K-Means | 0.130 | 0.193 | 0.322 | 0.415 |
| Log-mel (40) | Histograma directe (L2) | K-Means | 0.040 | 0.200 | 0.320 | 0.409 |
| Imatge · SIFT dens (128) | Arrel quadrada (Hellinger) | K-Means | 0.082 | 0.185 | 0.309 | 0.398 |
| Imatge · SIFT dens (128) | Arrel quadrada (Hellinger) | Ward | 0.065 | 0.177 | 0.305 | 0.395 |
| Imatge · SIFT dens (128) | Histograma directe (L2) | Ward | 0.067 | 0.183 | 0.295 | 0.383 |
| Imatge · SIFT dens (128) | Histograma directe (L2) | K-Means | 0.079 | 0.174 | 0.294 | 0.411 |
| Imatge · SIFT dens (128) | Hellinger + PCA (30D) | Ward | 0.104 | 0.160 | 0.281 | 0.382 |
