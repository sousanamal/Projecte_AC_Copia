# W4 · Recomanador musical (GTZAN)

Recomanador *content-based* que reutilitza el codi i els resultats de W1–W3 (`W3/BlocA/src`, sense modificar-lo).

## Com funciona
1. **Entrada**: un àudio → mateixes característiques que a W3 (`mfcc`/`mel`) → histograma BoAW (vocabulari K-Means **de train**).
2. **Classificador** (per defecte regressió logística C=0.01, el millor de W3) → `predict_proba` → gèneres candidats: el Top-1 sempre; el Top-2 només si `P(G2|x) >= T`.
3. **KNN** (cosinus) sobre el catàleg **restringit als gèneres candidats**.
4. **Rànquing combinat**: `Score(s) = ALPHA·Similitud(s) + (1−ALPHA)·P(gènere_s | x)`. És una puntuació de rànquing, **no** la probabilitat que la cançó agradi.

## Fitxers
| Fitxer | Què conté |
|---|---|
| `recomanador.py` | **Bloc de configuració** (a dalt de tot), entrenament/preparació (`prepare`), classe `Recommender`, funcions pures (`select_genres`, `rank_candidates`, `similarity_matrix`) |
| `avaluacio.py` | Ajust de T/ALPHA a validation (`validate`), avaluació final a test (`evaluate_test`), mètriques, exemples qualitatius |
| `main.py` | Línia d'ordres: `prepare`, `validate`, `recommend`, `evaluate`, `info` |
| `tests/` | 21 proves amb àudio sintètic (`pytest W4/Recomanador/tests -q`) |
| `artefactes/` (gitignored) | `vocabulari.joblib`, `cataleg.joblib`, `classificador_<empremta>.joblib` |
| `results/` | taules CSV/JSON/MD de validation i test (cada classificador desa els seus fitxers amb la seva empremta; no se sobreescriu res anterior) |

## Ús (des de l'arrel del repositori, amb GTZAN descarregat a `data/`)
```
python W4/Recomanador/main.py prepare     # un cop; reutilitza la memòria cau de W3/BlocA/cache
python W4/Recomanador/main.py validate    # tria T, ALPHA, escalat i distància NOMÉS amb validation
python W4/Recomanador/main.py recommend data/genres_original/jazz/jazz.00010.wav
python W4/Recomanador/main.py recommend --test-index 0
python W4/Recomanador/main.py evaluate    # test: executar un cop, al final
```

## Decisions i per què
- **Partició**: s'usa `W2/results/split.json` (699/150/150). Train = vocabulari + escalat + classificador + catàleg; validation = T, ALPHA, distància; test = només consultes.
- **Fuites**: el vocabulari es fa només amb train (`pipeline.get_bovw_dataset` de W3 l'ajusta amb train+val, per això no es reutilitza). El catàleg és train i no canvia. Una consulta no pot ser al catàleg (assert) i `recommend_audio` exclou el mateix nom de fitxer.
- **Coherència**: cada artefacte porta una empremta (característica, finestra, k, llavor, fitxers de train, classificador). Si la configuració canvia, `Recommender` no troba artefactes (o llança error si estan manipulats) en comptes d'usar-ne uns d'incompatibles.
- **Configuració inicial** (de W3): MFCC, n_fft=256, overlap=0.5, k=3000, logreg C=0.01. Amb 150 consultes de validation l'error estàndard és ≈ ±3.6 punts: mfcc/mel/logreg/svm són estadísticament indistingibles.
- **`img`**: només funciona per a cançons de GTZAN (els espectrogrames venen de Kaggle); per a àudio nou, `mfcc` o `mel`.
- **ALLOW_SAME_ARTIST**: GTZAN no té artista; només és possible `True`. Hi ha pistes de GTZAN amb duplicats/artistes repetits, de manera que les mètriques poden ser optimistes.
- **Distància**: la validation compara cosinus/euclidiana × L1/L2/arrel (Hellinger) amb la línia base sense classificador; es manté cosinus+L1 tret que un altre guanyi per més d'1 error estàndard. L'escalat min-max de la similitud també es valida (a `none` la similitud té un rang molt estret i gairebé no pesa davant P(gènere)).

## Què vol dir «relevant»
Una recomanació és **relevant si és del mateix gènere real que la cançó d'entrada**. És una aproximació (GTZAN només té gèneres), i té un límit: la precisió no pot superar gaire l'exactitud del classificador (~0.75). Per això s'inclouen:
- **Línia base sense classificador** (KNN sobre tot el catàleg): si el sistema no la supera, el classificador no aporta res.
- **Similitud acústica mitjana** i **diversitat** (gèneres distints/K i distància intra-llista), que no depenen de l'etiqueta.
- **Recall@K** brut (≈ K/70, minúscul) i **Recall normalitzat** = encerts/min(K, R).
Mètriques: Precision@K, Recall@K, NDCG@K (binari), diversitat; mitjana ± error estàndard, i diferències aparellades respecte a la base.

## Estat dels resultats
Les proves s'han executat amb àudio sintètic (només comproven el codi). **Els resultats reals (validation i test sobre GTZAN) s'han d'obtenir executant `validate` i `evaluate` amb les dades.** `SECOND_GENRE_THRESHOLD` és `None` fins que `validate` el fixa a `results/config_final.json`.

## Notes sobre fitxers d'altres setmanes (no modificats)
El README (D8–D10) i `analisi.md` de W3 parlen de K-fold/nested, però el codi fa un escombrat holdout en dues etapes i CV simple. No s'ha tocat; convé corregir-ho abans d'entregar.
