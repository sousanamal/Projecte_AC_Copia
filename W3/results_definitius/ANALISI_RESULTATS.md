# Anàlisi de resultats definitiva · W2 + W3 (Blocs A, B i C)

> **Fonts.** Tot el que hi ha aquí surt dels CSV ja generats a `W2/results/` i `W3/Bloc{A,B,C}/results/`. **No s'ha modificat ni recalculat cap CSV.** Els gràfics es regeneren amb
> `python W3/results_definitius/genera_grafics.py` (només llegeix).
> Aquest document substitueix l'anàlisi automàtica del Bloc A (`W3/BlocA/results/comparison/analisi.md`) i el resum de `W3/BlocA/analisi_final/`.

## 0. Resum executiu: configuració final

| Decisió | Tria | Evidència principal |
|---|---|---|
| Representació | **MFCC (20 coeficients)** | Amb 5-fold aparellat (849 pistes) MFCC guanya Log-Mel amb **els 3 classificadors**: +5.4 (LogReg), +3.8 (SVM), +2.2 (RF) punts, 4/5 folds cadascun (`05_mfcc_vs_logmel.png`) |
| Finestra | **n_fft = 1024** (46 ms) | Corba plana de 128 a 1024 i baixada a partir de 2048 (`02_nfft_continu_W2_W3.png`); 1024 és la més barata de la zona plana |
| Solapament | **25%** | Cap efecte mesurable (rang ≤ 0.3 pts a W2-MFCC); cost ×1.33 enfront de ×2 (50%) i ×4 (75%) (`03_solapament.png`) |
| Vocabulari | **k = 1000** | Pujada fins a k ≈ 500 i plateau fins a 3000 (`01_k_continu_W2_W3.png`); 1000 és dins del plateau a les dues setmanes i costa 1/3 de k=3000 |
| Classificador | **Regressió logística, C = 0.01** (SVM-RBF C=10, γ=0.3/d n'és equivalent) | 0.761 ± 0.030 vs 0.756 ± 0.037 (Δ = 0.5 ± 0.8 pts, dins del soroll); LogReg és més simple, més estable entre folds i sense gamma (`06`, `07`) |

**Canvi respecte al que pensàveu:** les dades **no** donen suport a Log-Mel. Si us voleu quedar amb una sola representació de manera coherent, ha de ser **MFCC**. A més, MFCC 1024/25% és justament la configuració barata que sí va passar a l'etapa 2 de W3 (5a de 12, indistingible de la 1a), mentre que Log-Mel 1024/25% hi va quedar fora (0.667, posició 10/12).

**Pendent abans de W4 (no fet aquí per no tocar CSV):** l'ajust dels classificadors de W3 es va fer amb MFCC fft=256, ov=50%, k=3000. Cal tornar-lo a executar amb la configuració final perquè els hiperparàmetres i les matrius corresponguin exactament al model que s'avaluarà al test:
`python W3/BlocA/experiments/03_classifiers.py --feature mfcc --n_fft 1024 --overlap 0.25 --k 1000`.
Esperem el mateix nivell (≈ 0.75) perquè tota la diferència entre 256/50% i 1024/25% és dins del soroll, però és el que s'ha de comprovar.

## Gràfics definitius (`W3/results_definitius/`)

| # | Fitxer | Què demostra |
|---|---|---|
| 01 | `01_k_continu_W2_W3.png` | Corba contínua de k (10 → 3000) unint W2 i W3 amb la mateixa finestra |
| 02 | `02_nfft_continu_W2_W3.png` | Corba contínua de n_fft (128 → 4096) unint W3 i W2 |
| 03 | `03_solapament.png` | Solapament sense efecte + cost relatiu de frames |
| 04 | `04_cost_frames_temps.png` | Només el panell dret d'`e1_03_frames_temps`: frames per pista vs temps, MFCC i Log-Mel |
| 05 | `05_mfcc_vs_logmel.png` | Per què els dos gràfics antics semblaven contradir-se |
| 06 | `06_classificadors_default_vs_ajustat.png` | Paràmetres per defecte (W2) vs millor ajustat (W3), mateixos 5 folds |
| 07 | `07_sensibilitat_hiperparametres.png` | Per què LogReg i RF són plans i SVM-RBF no |
| 08 | `08_matrius_confusio.png` | Matrius de confusió dels models finals (out-of-fold) |
| 09 | `09_blocB_ari_vs_grups.png` | Bloc B: ARI vs nombre de grups |
| 10 | `10_blocC_artista_vs_aleatori.png` | Bloc C: efecte de la fuga per artista |

---

## 1. Respostes a les preguntes metodològiques

### 1.1 Per què `01_millor_per_caracteristica.png` diu Log-Mel i `comparacio.png` diu MFCC? Quin és millor?

Els dos gràfics mesuren coses diferents, i només un dels dos té prou poder per decidir.

* **`01_millor_per_caracteristica` (W3)** mostra el **màxim de 25 configuracions** (etapa 2 del sweep), cadascuna mesurada **un sol cop sobre 150 pistes** amb un Random Forest per defecte. Cada punt té un error estàndard de ±3.6 punts. Quan es tria el màxim de 25 mesures sorolloses, el guanyador és en bona part el que ha tingut més sort (*biaix del guanyador*, o *winner's curse*). Si en lloc del màxim es mira la **mitjana** de les 25 configuracions, MFCC i Log-Mel **empaten**: 0.697 vs 0.702 (`05`, panell ①). El 0.753 de Log-Mel (fft=256, ov=50%, k=2000) és un pic aïllat: les seves configuracions veïnes fan 0.67–0.74.
* **`comparacio.png`** compara els classificadors **ajustats amb 5-fold sobre 849 pistes**, i MFCC i Log-Mel es mesuren **amb els mateixos folds**, de manera que es pot restar fold a fold (comparació aparellada). Això elimina la variabilitat deguda a quines pistes cauen a validació.

Resultat aparellat (MFCC − Log-Mel, mateixos 5 folds):

| Classificador | MFCC | Log-Mel | Δ (± EE) | Folds que guanya MFCC |
|---|---|---|---|---|
| Regressió logística | 0.761 | 0.707 | **+5.4 ± 2.3** | 4/5 |
| SVM-RBF | 0.756 | 0.718 | **+3.8 ± 1.2** | 4/5 (1 empat) |
| Random Forest | 0.689 | 0.667 | +2.2 ± 1.5 | 4/5 |

Fins i tot amb **el mateix classificador** que el sweep (RF), sota 5-fold MFCC queda per sobre (0.689 vs 0.667): el que canviava no era el classificador sinó el soroll de la mesura. A W2 passava el mateix: amb la mateixa validació, MFCC guanyava Log-Mel amb SVM (0.753 vs 0.680), LogReg (0.747 vs 0.680), kNN i NB, i només perdia amb RF (0.707 vs 0.720).

**Per què MFCC és millor per a aquest pipeline (justificació teòrica):**

1. **Decorrelació (DCT).** Les 40 bandes log-mel veïnes estan molt correlacionades (l'energia d'una banda prediu la de la del costat). La DCT que converteix log-mel en MFCC concentra la informació de l'envolupant espectral (el *timbre*) en pocs coeficients gairebé incorrelats. K-Means usa distància euclidiana i assumeix, implícitament, dimensions comparables i poc redundants: amb dades correlacionades, els centroides malbaraten capacitat descrivint redundància.
2. **Dimensió 20 vs 40.** Amb la mateixa k, cada centroide ha de cobrir un espai de 20 dimensions en lloc de 40. Les distàncies tenen més contrast i la quantització és més fiable (menys efecte de la *maledicció de la dimensionalitat*).
3. **Truncament = suavitzat.** Quedar-se amb els 20 primers coeficients descarta l'estructura fina (harmònics individuals, to) i conserva el timbre, que és el que més distingeix gèneres. Log-Mel conserva aquests detalls, que per a gènere són més aviat soroll i faciliten el sobreajust.
4. **Sobreajust.** Amb train ≈ 0.999 a tots els models, la diferència train−validació és més petita amb MFCC (LogReg: 0.24 vs 0.29; SVM: 0.24 vs 0.28), és a dir, generalitza millor.
5. **Cost.** 20 dimensions en lloc de 40 = la meitat de memòria i de temps de K-Means per frame. A l'etapa 1 de W3, la mateixa finestra 1024/25% va trigar 18 s amb MFCC i 25 s amb Log-Mel.

**Conclusió:** MFCC. No és "dins del soroll" quan es mesura bé: amb 5-fold aparellat la diferència és consistent amb els tres classificadors.

### 1.2 Què s'analitza quan les diferències són dins del soroll? Com es desempata?

**Primer, quantificar el soroll.** Amb una validació de 150 pistes i accuracy ≈ 0.70, l'error estàndard binomial és √(0.7·0.3/150) ≈ **3.7 punts**; la diferència entre dues configuracions mesurades independentment té EE ≈ 5.2 punts, de manera que diferències de menys de ~7–10 punts **no es poden distingir**. Amb 5-fold aparellat (849 pistes) l'EE de la diferència baixa a 1–2 punts.

**Un resultat "dins del soroll" no és un resultat buit**; s'ha d'explicar en quatre passos:

1. **Separar el que sí és un efecte del que no ho és.** Sí que hi ha efectes grans i clars: k = 10 → 500 (+23 punts a MFCC, molt per sobre del soroll); n_fft = 4096 a Log-Mel (−7 pts respecte a 512); SIFT `size` gran (−15 pts); SVM amb C=1 i gamma petita (−27 pts); el tipus de classificador (LogReg/SVM vs RF, +5–7 pts, supera el soroll); MFCC vs Log-Mel amb 5-fold. El que és pla (n_fft entre 128 i 1024, solapament, k ≥ 500, hiperparàmetres de LogReg/RF) també és informació: vol dir que el model és **robust** a aquests paràmetres.
2. **Definir la regió d'equivalència.** Totes les configuracions que no es distingeixen de la millor (|Δ| < 2·EE) formen un conjunt de candidats *estadísticament equivalents*. A l'etapa 1 de W3, les 12 finestres de MFCC eren indistingibles de la millor.
3. **Desempatar dins d'aquesta regió amb criteris secundaris, en aquest ordre:**
   * **Cost computacional** (frames per pista i temps): a igual accuracy, la configuració més barata (`04`).
   * **Parsimònia / regularització**: menys dimensions, k més petita, model més simple o més regularitzat (navalla d'Occam: amb la mateixa evidència, el model senzill generalitza millor).
   * **Estabilitat**: menor desviació entre folds o entre llavors; i, sobretot, **robustesa del veïnat**: preferir una configuració envoltada de configuracions bones (zona plana) a un pic aïllat, que probablement és soroll. Per exemple, MFCC 1024/25% dona 0.707–0.713 per a totes les k de 200 a 3000; el pic de Log-Mel 256/50% k=2000 (0.753) té veïns a 0.673.
   * **Replicació**: que el resultat es repeteixi en mesures independents (W2 i W3; holdout i 5-fold).
4. **Dir-ho explícitament** al professor: "les configuracions A, B i C són equivalents dins de ±X punts; triem A perquè costa N vegades menys i és estable".

### 1.3 Justificació de n_fft = 1024, solapament = 25% i representació final

**Mida de finestra (n_fft = 1024).**
* *Empíricament* (`02`): unint les dues setmanes, l'accuracy és plana de 128 a 1024 (MFCC: 0.684–0.707; Log-Mel: 0.67–0.70) i baixa a partir de 2048 (MFCC 0.685 → 0.675 a 4096; Log-Mel 0.660 → 0.623). On les dues setmanes se solapen (512 i 1024) donen el mateix nivell.
* *Teòricament:* la música és quasi estacionària només en trams de ~20–50 ms. Una finestra de 1024 mostres a 22 050 Hz dura **46 ms**: prou curta per no barrejar notes o cops consecutius en un mateix frame, i prou llarga per tenir resolució freqüencial (22 050 / 1024 ≈ 21.5 Hz per bin). Amb 2048–4096 (93–186 ms) cada frame barreja esdeveniments diferents i desdibuixa els transitoris (bateria, atacs), per això baixa. Amb 128–256 (6–12 ms) la resolució freqüencial és de 86–172 Hz: les bandes mel baixes queden amb molt pocs bins i el guany temporal no compensa.
* *Cost:* dins de la zona plana, 1024 és la que dona menys frames (862 per pista amb 25%, enfront de 3 446 amb 256/25% o 20 672 amb 128/75%), i per tant el K-Means i els histogrames més ràpids (`04`).

**Solapament (25%).**
* *Empíricament* (`03`): a W2 (3 llavors × 4 mides × 5 k), la mitjana per solapament és 0.624 / 0.624 / 0.627 / 0.625 a MFCC (rang 0.3 punts) i 0.597 / 0.604 / 0.612 / 0.611 a Log-Mel (rang 1.5 punts), molt per sota del soroll. A W3 no hi ha cap tendència monòtona (MFCC: 25% 0.702, 50% 0.683, 75% 0.695).
* *Teòricament:* el solapament no afegeix informació nova, només frames redundants (dos frames solapats al 75% comparteixen 3/4 de les mostres). L'histograma BoAW és una distribució normalitzada: més frames molt correlacionats estimen la mateixa distribució amb una mica menys de soroll, però per a clips de 30 s ja n'hi ha prou (862 frames). En canvi, el nombre de frames creix com 1/(1 − solapament): ×1.33 (25%), ×2 (50%), ×4 (75%).
* *Per què 25% i no 0%:* la finestra de Hann (la que usa librosa per defecte) val gairebé zero a les vores. Sense solapament, el so que cau a la frontera entre dos frames queda molt atenuat i un transitori curt pot desaparèixer. Amb un 25% aquestes zones queden cobertes parcialment per la finestra veïna, amb un cost només un 33% més alt. És el **mínim solapament que evita perdre les vores**, i qualsevol solapament més gran costa més sense millorar l'accuracy.

**Representació final:** MFCC (secció 1.1). L'elecció de Log-Mel no es pot justificar amb les dades; MFCC és millor amb 5-fold, és més compacta i és la representació per a la qual 1024/25% està validada a l'etapa 2.

**Hi ha alguna combinació clarament superior?** No. Cap finestra ni cap k és millor que MFCC 1024/25% fora del soroll (la millor finestra de l'etapa 1, 256/25%, fa 0.720 vs 0.707: Δ = 1.3 ± 5.2). Entre classificadors, LogReg i SVM-RBF són equivalents i tots dos superen el RF (+6.7 a +7.2 punts, 5/5 folds): aquest sí que és un efecte clar.

### 1.4 Per què la cerca d'hiperparàmetres és plana a LogReg i RF i no a SVM-RBF?

`07_sensibilitat_hiperparametres.png` (MFCC):

| Model | Rang d'accuracy a la graella | Train |
|---|---|---|
| Regressió logística (C 0.001–100) | 2.8 pts (0.8 pts si C ≥ 0.01) | 0.97–0.999 |
| Random Forest (9 combinacions) | 2.9 pts | 0.975–0.999 |
| SVM-RBF (C × γ, 12 combinacions) | **26.6 pts** (0.490–0.756) | 0.58–0.999 |

* **Regressió logística.** Els histogrames tenen d = 1000–3000 dimensions i només hi ha ≈ 680 pistes de train per fold: amb més dimensions que mostres, les 10 classes són **linealment separables** (train = 0.999). En aquesta situació, quan C és prou gran, la solució s'acosta a la de marge màxim i augmentar C només escala els pesos sense canviar la frontera. Només C = 0.001 regularitza prou per moure-la (train baixa a 0.97 i validació a 0.733).
* **Random Forest.** És un promig de 200–300 arbres; aquest promig ja és un regularitzador molt fort (redueix la variància). `max_features` i `min_samples_leaf` només canvien una mica la correlació entre arbres o la profunditat, i amb tants arbres l'efecte es compensa. És un resultat conegut: el RF és molt poc sensible als hiperparàmetres. Però el seu sostre és més baix (0.689) perquè divideix per una paraula cada cop, i amb histogrames dispersos de 3000 paraules cada paraula individual és poc informativa.
* **SVM-RBF.** γ controla l'**abast** del nucli gaussià K(x, x') = exp(−γ‖x − x'‖²) i C el cost dels errors. Són dos paràmetres que **interactuen**: amb γ petita i C petit (C=1, γ·d=0.03) el model és quasi lineal i molt regularitzat i **infraajusta** (train 0.58, validació 0.49); amb γ gran el nucli només "veu" els veïns immediats i la frontera es torna local. Entre aquests extrems hi ha una diagonal bona (C ≥ 10, γ·d 0.1–0.3), on torna a ser pla (0.746–0.756). Per això a l'SVM sí que cal ajustar, i és l'únic model on l'ajust aporta més de 2 punts (+4.5 amb Log-Mel, on el default γ = 1/d era massa gran).

Implicació pràctica: per a LogReg i RF, el valor per defecte de W2 ja era bo (`06`: +0.1 a +1.8 pts); el que importa és **quin** model, no els seus hiperparàmetres.

---

## 2. Bloc A · Calibració del classificador (GTZAN)

### 2.1 Protocol i soroll
* **Sweep (W2 i W3):** una partició train (699) → validation (150), test intacte. W2: graella completa n_fft {512…4096} × solapament {0…75%} × k {10…500}, 3 llavors de K-Means. W3: etapa 1 (k=1000 fixa, 12 finestres o 12 combinacions SIFT) i etapa 2 (5 millors × k {200…3000}), una llavor.
* **Classificadors i confiança (W3):** 5-fold estratificat sobre train+validation (849 pistes), diccionari reajustat dins de cada fold, mateixos folds per a totes les comparacions.
* **Soroll:** ±3.7 punts per mesura de 150 pistes; ±1–2 punts per a diferències aparellades amb 5-fold.

### 2.2 Representacions: MFCC, Log-Mel i Dense SIFT
| Representació | Millor sweep W3 (holdout, RF) | Millor 5-fold (classificador ajustat) | RF out-of-fold |
|---|---|---|---|
| MFCC (20) | 0.727 (256/50%, k=3000) | **0.761 ± 0.030** (LogReg C=0.01) | 0.688 |
| Log-Mel (40) | 0.753 (256/50%, k=2000) | 0.718 ± 0.022 (SVM C=10, γ=0.3/d) | 0.664 |
| Imatge · SIFT dens (128) | 0.647 (step=8, size=8, k=1000) | 0.666 ± 0.040 (SVM C=100, γ=0.1/d) | 0.628 |

* **MFCC > Log-Mel** amb 5-fold (secció 1.1).
* **SIFT dens** queda 5–10 punts per sota de l'àudio. Passar de columnes (W2, 0.591) a SIFT dens (W3, 0.647–0.666) millora, però continua sent la pitjor: l'espectrograma en imatge ha perdut l'escala absoluta (normalització de la imatge) i SIFT busca contorns invariants a rotació i escala, propietats que no tenen sentit en un espectrograma (on l'eix vertical és freqüència). El paràmetre que més importa és `size`: patches petits (8 px) són clarament millors que grans (32 px): 0.647 vs 0.507 amb step=8 (efecte de 14 punts, fora del soroll). `step` només canvia el nombre de descriptors (1944 → 486) i el cost.

### 2.3 Efecte de k (`01_k_continu_W2_W3.png`)
A W3 sola (k 200–3000) la corba semblava plana i semblava que k no importés; és perquè només es mirava la part alta. Unint-la amb W2, amb **la mateixa finestra** (MFCC 1024/25%):

| k | 10 | 50 | 100 | 200 | 500 | 1000 | 2000 | 3000 |
|---|---|---|---|---|---|---|---|---|
| W2 (3 llavors) | 0.471 | 0.644 | 0.656 | 0.693 | 0.704 | – | – | – |
| W3 | – | – | – | 0.707 | 0.707 | 0.707 | 0.713 | 0.707 |
| Temps W3 (s) | – | – | – | 6 | 10 | 18 | 35 | 52 |

* A k = 200 i 500 les dues setmanes coincideixen (Δ ≤ 1.4 punts), així que es poden llegir com una sola corba.
* **Pujada forta fins a k ≈ 200–500** (+23 punts des de k=10) i **plateau** a partir de 500: totes les k ≥ 500 són dins de ±3.7 punts del nivell del plateau (0.708).
* *Per què s'estabilitza:* amb k petita cada paraula agrupa sons molt diferents (quantització grollera) i l'histograma perd informació; quan k creix, les paraules ja separen els timbres rellevants i afegir-ne més només parteix grups que ja eren homogenis. A més, amb ≈ 860 frames per pista i k = 3000, l'histograma de cada pista té moltes paraules buides o amb 1 compte (més dispers i més sorollós), cosa que compensa la resolució guanyada. Mentrestant, el cost del K-Means creix linealment amb k (×5 de 500 a 3000).
* Log-Mel fa el mateix (panell dret; finestra 1024/50%, la mateixa a les dues setmanes), amb més soroll.
* **Decisió:** k = 1000 (al mig del plateau a les dues setmanes; k = 500 seria igual de vàlid i ~2× més barat, però queda just al genoll de la corba).

### 2.4 Mida de finestra i solapament
Vegeu 1.3 i `02` / `03`: zona plana 128–1024, degradació des de 2048 (més forta a Log-Mel: −7 pts a 4096), solapament sense efecte.

### 2.5 Cost computacional (`04_cost_frames_temps.png`)
* El nombre de frames per pista és determinista: 30 s · 22 050 / (n_fft · (1 − solapament)). La configuració triada en té **862**, 4× menys que 256/50% (5 168) i 24× menys que 128/75% (20 672).
* El temps mesurat (K-Means + histogrames + RF, k=1000) segueix els frames: 18 s (MFCC 1024/25%) vs 21–51 s (MFCC) i 25 s vs 26–172 s (Log-Mel). El temps d'una sola execució és sorollós, però l'ordre de magnitud és clar.
* La millor accuracy de l'etapa 1 (MFCC 256/25%, 0.720) costa 4× més frames per guanyar 1.3 punts que no es poden distingir del soroll.

### 2.6 Confiança i calibratge
Prediccions out-of-fold del RF (849 pistes):

| | Top-1 | Top-2 | Top-3 | Confiança mitjana quan encerta / quan falla | ECE |
|---|---|---|---|---|---|
| MFCC | 0.688 | 0.843 | 0.905 | 0.49 / 0.32 | 0.25 |
| Log-Mel | 0.664 | 0.810 | 0.896 | 0.49 / 0.32 | 0.23 |
| SIFT | 0.628 | 0.782 | 0.868 | 0.47 / 0.29 | 0.23 |

* Quan el model falla, el gènere correcte és la 2a opció en el 50% dels casos (MFCC): els errors són "a prop". Això és útil per al recomanador (llista top-3 ≈ 90%).
* El RF està **sota-confiat** (diu 0.49 de mitjana quan encerta el 69%): les probabilitats del RF són la fracció d'arbres que voten, que es reparteixen molt amb 10 classes. ECE ≈ 0.25 tant a W2 com a W3. Si al producte final s'han de mostrar probabilitats, convé calibrar-les (Platt o isotònica) o fer servir les de la regressió logística, que per construcció són més ben calibrades.
* La confiança és informativa (encerta 0.49 vs falla 0.32): es pot fer servir com a llindar de "no segur".

### 2.7 Comparativa dels 3 classificadors ajustats (`06`, `07`, `08`)
| | Reg. logística | SVM-RBF | Random Forest |
|---|---|---|---|
| MFCC | **0.761 ± 0.030** (C=0.01) | 0.756 ± 0.037 (C=10, γ=0.3/d) | 0.689 ± 0.033 (mf=0.1, msl=1) |
| Log-Mel | 0.707 ± 0.033 (C=1) | 0.718 ± 0.022 (C=10, γ=0.3/d) | 0.667 ± 0.049 (mf=0.1, msl=1) |
| SIFT | 0.662 ± 0.041 (C=0.01) | 0.666 ± 0.040 (C=100, γ=0.1/d) | 0.629 ± 0.045 (per defecte) |

* **LogReg ≈ SVM** a les tres representacions (Δ ≤ 1.2 pts, dins del soroll). **Tots dos superen el RF** amb MFCC (+7.2 i +6.7 pts, 5/5 folds) i Log-Mel (+4.0 i +5.2 pts).
* *Per què:* els histogrames BoAW són vectors d'alta dimensió i dispersos on la informació està repartida en moltes paraules alhora. Un model lineal (o un nucli suau) combina totes les paraules; un arbre en mira una per divisió.
* **Default vs ajustat:** l'ajust aporta ≤ 1.8 punts excepte SVM amb Log-Mel (+4.5). El valor per defecte de W2 ja era bo per a LogReg i RF.
* **Tria final: regressió logística (C=0.01)**. Empata amb l'SVM, però és més simple (un sol hiperparàmetre), és la més regularitzada de les equivalents, té la menor std entre folds de les dues (0.030 vs 0.037), és la més ràpida i dona probabilitats més ben calibrades.
* **Matrius de confusió** (`08`): classical (82/85), metal i pop són els més fàcils; els errors es concentren en parells acústicament propers: **rock → disco (14) / country**, **hiphop ↔ reggae (13)**, **country → rock (8)**. Les tres matrius tenen el mateix patró: és una limitació de la representació (timbre mitjà de la cançó), no del classificador.

### 2.8 Límits
* Les xifres de 5-fold són lleugerament optimistes (es tria el màxim de la graella sobre els mateixos folds); la xifra honesta és la del test (W4).
* GTZAN no té metadades d'artista: hi pot haver fuga per artista entre folds (el Bloc C mostra que això infla l'accuracy).
* El sweep de W3 és d'una sola llavor i un sol fold: serveix per descartar zones dolentes, no per ordenar configuracions properes.

---

## 3. Bloc B · Aprenentatge no supervisat (clustering)

**Dades:** 849 pistes (train+validation, test intacte); etiquetes només per avaluar. Configuració BoAW de l'escombrat K-fold anterior: MFCC 256/50% k=1000; Log-Mel 1024/75% k=1000; SIFT k=500.

### 3.1 Preprocessament (`W3/BlocB/results/comparison/`)
| | K-Means · ARI (G=10) | | |
|---|---|---|---|
| | Directe (L2) | Hellinger | Hellinger + PCA 30D |
| MFCC | 0.230 | **0.256** | 0.236 |
| Log-Mel | 0.200 | 0.239 | 0.232 |
| SIFT | 0.174 | 0.185 | 0.193 |

* **Hellinger** (arrel quadrada) és el que més ajuda a l'ARI (+2.6 a +3.9 pts a l'àudio): redueix el pes de les paraules molt freqüents, que dominen la distància euclidiana.
* **PCA 30D** gairebé duplica el Silhouette (MFCC 0.078 → 0.144) però no millora l'ARI (fins i tot baixa 2 pts a MFCC): fa els grups més compactes geomètricament, no més alineats amb els gèneres. Es manté perquè accelera els algorismes i fa estables el GMM i l'espectral, però cal dir-ho amb precisió: la millora és de cohesió, no de correspondència amb el gènere.

### 3.2 Nombre de grups i algorismes (`09_blocB_ari_vs_grups.png`)
* L'**ARI** té el màxim a **G = 10 (MFCC, 0.236)**, **G = 11 (Log-Mel, 0.233)** i **G = 6 (SIFT, 0.200)**, i baixa a 0.12–0.18 cap a G = 30. La puresa i l'NMI continuen pujant amb G perquè fragmentar sempre fa grups més purs: no serveixen per triar G.
* **K-Means** és el millor algorisme o empata amb el millor a totes tres representacions; Ward i Espectral fan pics semblants a G ≈ 14–22 a MFCC. Les diferències entre algorismes (1–4 punts d'ARI) són petites.
* Un ARI ≈ 0.24 vol dir que els grups capturen **part** de l'estructura de gènere (0 = atzar), però lluny d'una correspondència 1 a 1. Coherent amb el Bloc A: la representació separa bé alguns gèneres i barreja els propers.

### 3.3 Interpretació
* Grups gairebé purs: classical (puresa 0.80–1.00), metal (0.94–0.97), una part de blues i pop. Grups barrejats: disco, rock, country, reggae, hiphop (puresa 0.23–0.49). És **el mateix patró** que les matrius de confusió supervisades: els gèneres que el classificador confon són els que el clustering no separa.
* GMM `diag`: la certesa mitjana continua sent molt alta (0.97–0.99) però apareix una cua de pistes frontereres; útil per al recomanador (cançons "entre dos estils").
* MFCC i Log-Mel donen pràcticament el mateix ARI; la imatge és pitjor, com al Bloc A.
* **Límit:** la configuració BoAW del Bloc B no és la final (MFCC 1024/25% k=1000). Tenint en compte que n_fft i k són plans al Bloc A, no esperem canvis rellevants, però per coherència es podria refer amb la configuració final.

---

## 4. Bloc C · FMA i split per artista

**Dades:** 300 pistes de FMA (hiphop, pop, rock; atzar = 33%), 224 artistes. Split per artista 70/15/15 (210/45/45) amb **0 artistes compartits**; split aleatori estratificat amb **38% de validació i 29% de test** amb artista vist a train. Cada partició té el seu propi escombrat i ajust de classificadors.

### 4.1 Calibració (5-fold, `10`, panell esquerre)
| | Split aleatori | Split per artista | Δ |
|---|---|---|---|
| MFCC · RF | 0.671 ± 0.064 | 0.635 ± 0.112 | −3.6 |
| MFCC · SVM | 0.624 ± 0.061 | 0.612 ± 0.080 | −1.2 |
| MFCC · LogReg | 0.635 ± 0.057 | 0.588 ± 0.103 | −4.7 |
| Log-Mel · RF | 0.635 ± 0.018 | 0.600 ± 0.086 | −3.5 |

* Els 6 parells van en la mateixa direcció: **el split per artista dona entre 1 i 5 punts menys** en validació creuada, i la std entre folds és el doble (els folds agrupats per artista són més heterogenis).
* Aquí, al contrari que a GTZAN, el **RF és el millor classificador**: amb 3 classes i només ~200 pistes per entrenar, els models lineals sobre 1000 dimensions sobreajusten més (std 0.10).

### 4.2 Test (`10`, panell dret)
| Partició | Millor combinació | Train | Val | **Test** |
|---|---|---|---|---|
| Aleatori | Log-Mel 1024/50%, k=500, RF | 1.00 | 0.644 | **0.711** |
| Per artista | MFCC 256/75%, k=1000, RF | 1.00 | 0.667 | **0.511** |

* **Diferència al test: +20 punts** a favor del split aleatori. Amb 45 pistes de test cada xifra té EE ≈ 7 pts (EE de la diferència ≈ 10 pts), és a dir, la diferència és ≈ 2 EE: és un indici fort però amb poques pistes.
* Observeu la incoherència interna del split aleatori: el test (0.711) és **més alt** que la validació (0.644), cosa que s'explica perquè les pistes de test comparteixen artista amb el train (el model reconeix "l'artista", no el gènere). Amb el split per artista el test baixa respecte a la validació, com s'esperaria d'una estimació honesta.
* Les dues particions trien configuracions diferents, així que la diferència barreja fuga i elecció de configuració; la comparació de 5-fold (4.1), que manté la configuració per classificador, confirma la direcció amb una magnitud més moderada (1–5 pts).

### 4.3 Implicacions per a GTZAN i W4
* **La fuga per artista infla l'accuracy.** GTZAN no té metadades d'artista i el seu 5-fold no la pot evitar: el 0.76 de GTZAN s'ha de llegir com una **cota superior**.
* El test fora de distribució de W4 (FMA amb split per artista) és el que donarà la xifra realista.
* Amb només 300 pistes i 3 gèneres, el Bloc C no es pot comparar numèricament amb GTZAN (10 gèneres); el que es pot comparar és la **direcció** de l'efecte.

---

## 5. Conclusions per a la fase final
1. **Pipeline:** MFCC (20), n_fft = 1024, solapament = 25%, k = 1000, regressió logística (C = 0.01). L'SVM-RBF (C = 10, γ = 0.3/d) és una alternativa equivalent.
2. **Què es pot defensar com a efecte real:** k petita vs gran; finestres llargues (≥ 2048) pitjors; MFCC > Log-Mel > SIFT; LogReg/SVM > RF a GTZAN; fuga per artista.
3. **Què és robust (pla):** n_fft 128–1024, solapament, k ≥ 500, hiperparàmetres de LogReg i RF. Dins d'aquestes zones s'ha triat per cost, parsimònia i estabilitat.
4. **Pendent:** reexecutar `03_classifiers.py` amb la configuració final i avaluar el test (W2) i FMA per artista (W4) un sol cop.
