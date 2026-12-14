# Bloc B - Aprenentatge No Supervisat (Clustering)

## 1. Objectiu i plantejament metodològic
L'objectiu d'aquest bloc és explorar si les pistes d'àudio formen agrupacions naturals a l'espai acústic sense utilitzar les etiquetes de gènere durant l'entrenament, i comprovar en quina mesura aquests clústers corresponen als 10 gèneres reals.

* **Dades utilitzades:** Es treballa exclusivament sobre les **849 pistes** del conjunt `train + validation` per evitar qualsevol fuita d'informació (*data leakage*) cap al conjunt de `test`.
* **Modalitats avaluades:** S'analitzen les tres representacions *Bag-of-Audio-Words* (BoAW) construïdes amb la millor configuració trobada al Bloc A: **MFCC**, **Log-mel** i **Imatge d'espectrograma (`img`)**.
* **Per què mantenir una $k$ gran al diccionari BoAW:** Tot i que el clustering treballa en un espai reduït, es manté la mida de vocabulari òptima del Bloc A ($k = 500 - 2000$). Utilitzar una $k$ petita d'entrada provocaria una quantització grollera que barrejaria timbres diferents dins la mateixa paraula acústica; en canvi, mantenir un vocabulari ric i comprimir-lo després amb PCA preserva els detalls acústics rellevants i elimina només la redundància i el soroll.

---

## 2. Preprocessament i reducció de dimensionalitat
Els histogrames BoAW crus pateixen la **maledicció de la dimensionalitat**: en espais de 500 a 2.000 dimensions, les distàncies euclidianes entre parelles de cançons tendeixen a igualar-se (pèrdua de contrast) i les cel·les buides o amb soroll de fons dominen el càlcul. 

Per resoldre-ho, s'ha avaluat l'impacte de tres transformacions (`04_compare_features.py`):

1. **Histograma directe (normalització $L_2$):** Línia base on les paraules acústiques més freqüents monopolitzen la distància.
2. **Transformació de Hellinger (arrel quadrada + normalització $L_2$):** Suavitza el pes dominant dels patrons repetitius i equilibra l'aportació de les paraules discriminatives.
3. **Hellinger + PCA (30 dimensions):** Projecta els histogrames transformats sobre les 30 components principals que retenen la màxima variància real. Aquesta combinació millora substancialment la compacitat i la separació dels clústers respecte als histogrames directes.

---

## 3. Mètriques d'avaluació (per què no s'utilitza Accuracy)
A diferència del Bloc A, en aquest bloc no s'avalua el rendiment mitjançant *Accuracy* per tres raons metodològiques:

* **Objectius diferents:** Un classificador supervisat optimitza fronteres per encertar etiquetes humanes, mentre que el clustering agrupa per similitud acústica intrínseca; fusionar dos estils propers (com *rock* i *country*) és acústicament coherent tot i que una *accuracy* 1-a-1 ho penalitzaria com a error.
* **Incompatibilitat fora de $G = 10$:** L'emparellament bijectiu (algorisme hongarès) només té sentit amb exactament 10 grups i deixa de ser aplicable quan s'explora la granularitat natural entre 5 i 30 clústers.
* **Avaluació integral amb mètriques de clustering:** S'utilitzen quatre mètriques complementàries:
  * **Silhouette Score (interna):** Mesura la cohesió interna respecte a la separació entre clústers sense mirar etiquetes.
  * **ARI (*Adjusted Rand Index*, externa):** Mesura la coincidència per parelles amb els gèneres reals corregida per l'atzar ($ARI = 0$ correspon a l'atzar pur). Penalitza tant ajuntar gèneres diferents com fragmentar un mateix gènere en molts subgrups.
  * **NMI (*Normalized Mutual Information*, externa):** Quantifica la informació compartida entre els clústers i els gèneres reals.
  * **Puresa (*Purity*, externa):** Percentatge de pistes de cada clúster que pertanyen al seu gènere majoritari.

---

## 4. Algorismes comparats i ajust del GMM
S'han avaluat quatre paradigmes d'agrupament (`01_sweep.py` i `03_classifiers.py`):

* **K-Means (particional):** Assumeix clústers esfèrics de mida similar mitjançant centroides.
* **Clustering Aglomeratiu amb criteri de Ward (jeràrquic):** Fusiona iterativament els parells de clústers que minimitzen l'increment de la variància interna, generant grups compactes i equilibrats.
* **Clustering Espectral (basat en grafs):** Construeix un graf de veïns més propers (`nearest_neighbors`) per capturar estructures no lineals i varietats corbes a l'espai acústic.
* **GMM — *Gaussian Mixture Models* (probabilístic / *soft clustering*):** Modela les dades com una barreja de distribucions gaussianes i estima la probabilitat de pertinença de cada pista a cada grup (`02_confidence.py`).
  * **Canvi de covariància (`full` $\rightarrow$ `diag`):** Inicialment, amb matrius de covariància completes (`full`) en 30 dimensions, l'elevat nombre de paràmetres provocava que les probabilitats col·lapsessin cap a 0 o 1 (probabilitat màxima mitjana de $1.00$), comportant-se de manera rígida com K-Means. En canviar a covariància diagonal (`diag`), es redueix el sobreajustament, s'accelera el càlcul i apareix una cua de pistes frontereres amb probabilitats intermèdies ($0.55 - 0.95$) que permet detectar cançons híbrides entre estils.

---

## 5. Selecció del nombre de grups (escombrat de $G = 5$ a $G = 30$)
L'escombrat de 5 a 30 clústers permet determinar el nombre òptim de grups sense assumir a priori $G = 10$:

* **Criteri d'aturada basat en ARI i Silhouette:** Tant la Puresa com l'NMI creixen monòtonament amb el nombre de grups (arribant al 100% trivial de puresa a $G = 849$, cosa que equival a memoritzar sense generalitzar). Per evitar aquesta inflació artificial, s'utilitza l'**ARI** com a criteri principal d'ordenació i selecció, ja que arriba a un màxim al voltant de $G = 10 - 12$ i cau o s'estanca a partir de $G > 20$ quan els gèneres es comencen a fragmentar en subgrups petits.
* **Resultats per modalitat i algorisme:** K-Means i Ward assoleixen els millors valors globals d'ARI (al voltant de $0.236$ amb K-Means a $G = 10$ en MFCC, molt per sobre del $0.00$ de l'atzar), mentre que el Clustering Espectral destaca en NMI per la seva capacitat de seguir geometries locals no lineals.

---

## 6. Anàlisi qualitativa: matriu grup $\times$ gènere i projecció t-SNE
* **Heatmap grup $\times$ gènere:** Mostra una clara dicotomia acústica. Els gèneres amb una signatura tímbrica i espectral molt marcada (com *classical* o *metal*) s'agrupen en clústers altament purs, mentre que gèneres que comparteixen instrumentació i estructura rítmica (com *rock*, *country* i *blues*) es reparteixen i se solapen entre diversos clústers.
* **Visualització 2D amb t-SNE:** La projecció no lineal en 2 dimensions confirma visualment els resultats quantitatius: en comparar els punts acolorits per gènere real amb els acolorits pel clúster assignat, s'observa que els algorismes recuperen les grans illes acústiques de l'espai BoAW, i que les discrepàncies amb les etiquetes humanes es concentren precisament a les zones de transició on els gèneres se superposen de manera natural.

---

## 7. Estructura del codi (`W3/BlocB/`)
* `experiments/_common.py`: Càrrega dels histogrames BoAW de `train+val` reutilitzant el codi del Bloc A, transformacions ($L_2$, Hellinger, PCA 30D) i càlcul de mètriques (Silhouette, ARI, NMI, Puresa).
* `experiments/00_run_all.py`: Script orquestrador que executa tot el flux d'experiments per a `mfcc`, `mel` i `img`.
* `experiments/01_sweep.py` i `experiments/sweep_plots.py`: Escombrat de $G = 5$ a $G = 30$ per a K-Means, Ward, GMM i Espectral, generant les corbes d'evolució i el rànquing ordenat per ARI.
* `experiments/02_confidence.py`: Anàlisi probabilística amb GMM (`covariance_type="diag"`), distribució de certesa d'assignació i matriu creuada grup $\times$ gènere.
* `experiments/03_classifiers.py`: Comparativa directa dels quatre algorismes a $G = 10$ i projecció 2D t-SNE (gèneres reals vs. clústers descoberts).
* `experiments/04_compare_features.py`: Avaluació comparativa de l'impacte del preprocessament (Directe vs. Hellinger vs. Hellinger + PCA) a través de les tres modalitats.