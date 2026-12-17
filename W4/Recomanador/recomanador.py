"""Recomanador musical content-based: classificador de gènere + KNN sobre histogrames BoAW (GTZAN).

Reutilitza el codi de W3/BlocA/src (neteja, partició, característiques, diccionari K-Means, histogrames).
Aquest fitxer conté: (1) LA CONFIGURACIÓ (l'únic lloc on cal tocar paràmetres), (2) l'entrenament/preparació
(vocabulari + classificador + catàleg, només amb TRAIN), (3) el recomanador en si.
L'avaluació (ajust de T i ALPHA a validation, test final) és a avaluacio.py; l'entrada de línia d'ordres,
a aquest fitxer. El vocabulari i el classificador es carreguen de l'artefacte final de W4.

Flux:
  PREPARACIÓ (prepare)   : carrega l'artefacte final de W4/Classificador final -> transforma el train en catàleg.
                           No ajusta el K-Means ni el classificador.
  RECOMANACIÓ (Recommender): àudio -> MATEIX pipeline -> histograma BoAW -> predict_proba -> gèneres candidats
                           -> similitud amb el catàleg -> score = ALPHA*sim + (1-ALPHA)*P(gènere) -> top-K.
"""
import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
BLOC_A = REPO_ROOT / "W3" / "BlocA"
if str(BLOC_A) not in sys.path:
    sys.path.insert(0, str(BLOC_A))          # així «from src...» és el src de W3/BlocA

# ==================================================================================================
#  CONFIGURACIÓ  (únic lloc on es canvien paràmetres; la resta de fitxers la llegeixen d'aquí)
# ==================================================================================================

# ---- 1. Processament de l'àudio -------------------------------------------------------------------
# Configuració final de W4/Classificador final; el model ja s'ha ajustat amb train+validation.
FEATURE_TYPE = "mfcc"      # "mfcc" | "mel" | "img"   («img» només funciona per a cançons de GTZAN, vegeu README)
N_FFT = 1024               # mida de la finestra FFT
OVERLAP = 0.25             # solapament entre finestres (25 %)
KMEANS_K = 1000            # nombre de centres del vocabulari = DIMENSIÓ de l'histograma BoAW (NO és el nombre de recomanacions)
RANDOM_STATE = 42          # llavor del K-Means, del classificador i de les particions auxiliars
SIFT_STEP = None           # només «img»: None = el de BlocA/src/config.py (el millor trobat va ser step=8)
SIFT_SIZE = None           # només «img»: None = el de BlocA/src/config.py (el millor trobat va ser size=8)

# ---- 2. Classificador (el que dona les probabilitats de gènere) ----------------------------------------
# Models provats a W2/W3: "logreg", "svm", "random_forest", "gnb" (Gaussian NB), "knn".
CLASSIFIER = "svm"
CLASSIFIER_PARAMS = {"C": 100, "gamma_f": 0.03}
#   claus acceptades:  logreg {C} · svm {C, gamma_f | gamma} · random_forest {max_features, min_samples_leaf, n_estimators}
#                      gnb {} · knn {n_neighbors}

# ---- 3. Recomanador ---------------------------------------------------------------------------------
N_RECOMMENDATIONS = 5             # nombre de cançons que es retornen (≠ KMEANS_K)
N_GENRES = 2                      # màxim de gèneres candidats (el 1r sempre; els altres si P >= SECOND_GENRE_THRESHOLD)
SECOND_GENRE_THRESHOLD = None     # PENDENT: es determina a validation (avaluacio.py validate -> results/config_final.json)
DISTANCE_METRIC = "cosine"        # "cosine" | "euclidean"
BOAW_NORM = "l1"                  # representació per a la distància: "l1" (histograma tal com és) | "l2" | "sqrt" (Hellinger)
SIMILARITY_SCALING = "none"       # "none" (formula tal qual) | "minmax" (similitud reescalada a [0,1] dins dels candidats)
ALPHA = 0.8                       # pes de la similitud al score; valor INICIAL orientatiu (es refina a validation)
ALLOW_SAME_ARTIST = True          # GTZAN no té metadades d'artista: només True és possible (vegeu README)
USE_TUNED_PARAMS = True           # si existeix results/config_final.json (de validation) i casa amb aquesta configuració,
                                  # els seus T, ALPHA, mètrica, norma i escalat substitueixen els de dalt

# ---- 4. Rutes (None = per defecte; només es canvien a les proves) -------------------------------------
DATA_DIR = None                   # None = <repo>/data/genres_original (el de BlocA)
VALID_FILES_CACHE = None          # None = BlocA/cache/valid_files.json
CACHE_DIR = HERE / "cache"       # memòria cau local del recomanador (només transforma les pistes de catàleg)
SPLIT_PATH = None                 # None = W2/results/split.json (la partició oficial del projecte)
ARTIFACTS_DIR = HERE / "artefactes"
RESULTS_DIR = HERE / "results"
FINAL_MODEL_PATH = REPO_ROOT / "W4" / "Classificador final" / "model_final_mfcc_fft1024_hop768_k1000.joblib"

# ==================================================================================================
#  FI DE LA CONFIGURACIÓ
# ==================================================================================================

CONFIG_KEYS = ["FEATURE_TYPE", "N_FFT", "OVERLAP", "KMEANS_K", "RANDOM_STATE", "SIFT_STEP", "SIFT_SIZE",
               "CLASSIFIER", "CLASSIFIER_PARAMS", "N_RECOMMENDATIONS", "N_GENRES", "SECOND_GENRE_THRESHOLD",
               "DISTANCE_METRIC", "BOAW_NORM", "SIMILARITY_SCALING", "ALPHA", "ALLOW_SAME_ARTIST",
               "USE_TUNED_PARAMS", "DATA_DIR", "VALID_FILES_CACHE", "CACHE_DIR", "SPLIT_PATH",
               "ARTIFACTS_DIR", "RESULTS_DIR", "FINAL_MODEL_PATH"]

from src import features as _features                                           # noqa: E402
from src.boaw import histograms                                                  # noqa: E402
from src.cleaning import get_valid_files, inspect_audio                         # noqa: E402
from src.config import TEST_SIZE, VAL_SIZE, W2_SPLIT                            # noqa: E402
from src.data import make_split, take                                           # noqa: E402
from src.features import _audio_one, default_n_mels, extract_tracks, hop_from_overlap   # noqa: E402

from sklearn.ensemble import RandomForestClassifier                             # noqa: E402
from sklearn.linear_model import LogisticRegression                             # noqa: E402
from sklearn.model_selection import train_test_split                            # noqa: E402
from sklearn.naive_bayes import GaussianNB                                      # noqa: E402
from sklearn.neighbors import KNeighborsClassifier                              # noqa: E402
from sklearn.pipeline import make_pipeline                                      # noqa: E402
from sklearn.preprocessing import StandardScaler                                # noqa: E402
from sklearn.svm import SVC                                                     # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)   # sklearn avisa que C de LogisticRegression canviarà de nom

CLASSIFIER_KEYS = {"logreg": {"C"}, "svm": {"C", "gamma_f", "gamma"},
                   "random_forest": {"max_features", "min_samples_leaf", "n_estimators"},
                   "gnb": set(), "knn": {"n_neighbors"}}


# ----------------------------------------------------------------------------------- configuració
def current_config(**overrides):
    """Còpia de la configuració de dalt (com a diccionari). `overrides` permet substituir-ne valors (proves)."""
    g = globals()
    cfg = {k: g[k] for k in CONFIG_KEYS}
    cfg["CLASSIFIER_PARAMS"] = dict(cfg["CLASSIFIER_PARAMS"])
    for k, v in overrides.items():
        if k not in cfg:
            raise KeyError(f"Paràmetre desconegut: {k}")
        cfg[k] = v
    return cfg


def validate_config(cfg):
    """Comprova que la configuració té sentit abans de fer res (falla aviat i amb un missatge clar)."""
    if cfg["FEATURE_TYPE"] not in ("mfcc", "mel", "img"):
        raise ValueError("FEATURE_TYPE ha de ser 'mfcc', 'mel' o 'img'")
    if cfg["CLASSIFIER"] not in CLASSIFIER_KEYS:
        raise ValueError(f"CLASSIFIER ha de ser un de {sorted(CLASSIFIER_KEYS)}")
    bad = set(cfg["CLASSIFIER_PARAMS"]) - CLASSIFIER_KEYS[cfg["CLASSIFIER"]]
    if bad:
        raise ValueError(f"Hiperparàmetres no vàlids per a {cfg['CLASSIFIER']}: {sorted(bad)} "
                         f"(acceptats: {sorted(CLASSIFIER_KEYS[cfg['CLASSIFIER']])})")
    if cfg["DISTANCE_METRIC"] not in ("cosine", "euclidean"):
        raise ValueError("DISTANCE_METRIC ha de ser 'cosine' o 'euclidean'")
    if cfg["BOAW_NORM"] not in ("l1", "l2", "sqrt"):
        raise ValueError("BOAW_NORM ha de ser 'l1', 'l2' o 'sqrt'")
    if cfg["SIMILARITY_SCALING"] not in ("none", "minmax"):
        raise ValueError("SIMILARITY_SCALING ha de ser 'none' o 'minmax'")
    if not 0.0 <= cfg["ALPHA"] <= 1.0:
        raise ValueError("ALPHA ha d'estar entre 0 i 1")
    if cfg["N_RECOMMENDATIONS"] < 1 or cfg["N_GENRES"] < 1 or cfg["KMEANS_K"] < 2:
        raise ValueError("N_RECOMMENDATIONS, N_GENRES i KMEANS_K han de ser positius (KMEANS_K >= 2)")
    t = cfg["SECOND_GENRE_THRESHOLD"]
    if t is not None and not 0.0 <= t <= 1.0:
        raise ValueError("SECOND_GENRE_THRESHOLD ha d'estar entre 0 i 1 (o None si és pendent)")
    if not cfg["ALLOW_SAME_ARTIST"]:
        raise ValueError("ALLOW_SAME_ARTIST=False no es pot complir: GTZAN no té metadades d'artista.")
    return cfg


def _h(obj):
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]


def vocab_fingerprint(cfg, train_files):
    """Empremta de TOT el que determina el vocabulari i el catàleg: característica, finestra, k, llavor i fitxers de train."""
    img = cfg["FEATURE_TYPE"] == "img"
    return _h(dict(feature=cfg["FEATURE_TYPE"], n_fft=0 if img else cfg["N_FFT"], overlap=0.0 if img else cfg["OVERLAP"],
                   k=cfg["KMEANS_K"], seed=cfg["RANDOM_STATE"],
                   sift=[cfg["SIFT_STEP"], cfg["SIFT_SIZE"]] if img else None, train=_h(sorted(train_files))))


def classifier_fingerprint(cfg, vfp):
    return _h(dict(vocab=vfp, clf=cfg["CLASSIFIER"], params=cfg["CLASSIFIER_PARAMS"]))


def paths(cfg):
    from src.config import CACHE_DIR as A_CACHE, DATA_DIR as A_DATA
    return dict(data=Path(cfg["DATA_DIR"]) if cfg["DATA_DIR"] else A_DATA,
                valid=Path(cfg["VALID_FILES_CACHE"]) if cfg["VALID_FILES_CACHE"] else A_CACHE / "valid_files.json",
                artifacts=Path(cfg["ARTIFACTS_DIR"]), results=Path(cfg["RESULTS_DIR"]))


# ----------------------------------------------------------------------------------- dades i partició
def get_split(files, y, cfg):
    """Partició train/val/test (índexs sobre `files`). Per defecte la de W2 (mateix test que a tot el projecte);
    només si no existeix es crea una de nova (70/15/15 estratificada, llavor RANDOM_STATE) i es desa a SPLIT_PATH."""
    p = cfg["SPLIT_PATH"]
    if p is None and W2_SPLIT.exists():
        return make_split(files, y)                              # BlocA/src/data.py: només llegeix la de W2
    p = Path(p) if p else HERE / "results" / "split.json"
    if not p.exists():
        idx = np.arange(len(files))
        trval, te = train_test_split(idx, test_size=TEST_SIZE, stratify=y, random_state=cfg["RANDOM_STATE"])
        tr, va = train_test_split(trval, test_size=VAL_SIZE / (1 - TEST_SIZE), stratify=y[trval],
                                  random_state=cfg["RANDOM_STATE"])
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"train": [files[i] for i in tr], "val": [files[i] for i in va],
                                 "test": [files[i] for i in te]}, indent=1))
    saved = json.loads(p.read_text())
    pos = {f: i for i, f in enumerate(files)}                    # els fitxers corruptes (no a `files`) queden fora
    return {k: np.array([pos[f] for f in v if f in pos]) for k, v in saved.items()}


def get_dataset(cfg):
    """(files, y, genres, split) amb comprovacions: fitxers vàlids, particions disjuntes, tots els gèneres a train."""
    p = paths(cfg)
    files, y, genres = get_valid_files(data_dir=p["data"], cache_file=p["valid"])
    y = np.asarray(y)
    split = get_split(files, y, cfg)
    s = {k: set(map(int, v)) for k, v in split.items()}
    assert not (s["train"] & s["val"] or s["train"] & s["test"] or s["val"] & s["test"]), "Particions NO disjuntes"
    assert max(max(v) for v in s.values()) < len(files), "Índexs de partició fora de rang"
    assert set(y[split["train"]]) == set(range(len(genres))), "Falta algun gènere al train"
    return files, y, genres, split


def get_tracks(cfg, files):
    """Matrius de frames de TOTES les pistes (memòria cau de BlocA: no es recalcula si ja existeix)."""
    if cfg["CACHE_DIR"]:
        _features.CACHE_DIR = Path(cfg["CACHE_DIR"])             # només a les proves (no embrutar la memòria cau real)
    img = cfg["FEATURE_TYPE"] == "img"
    return extract_tracks(files, cfg["FEATURE_TYPE"], 0 if img else cfg["N_FFT"], 0.0 if img else cfg["OVERLAP"],
                          data_dir=paths(cfg)["data"], sift_step=cfg["SIFT_STEP"], sift_size=cfg["SIFT_SIZE"])


# ----------------------------------------------------------------------------------- classificador
def make_classifier(name, params, d, seed):
    """Construeix el classificador amb els MATEIXOS models/hiperparàmetres que BlocA/experiments/03_classifiers.py.
    d = dimensió de l'histograma (= KMEANS_K). Tots tenen predict_proba (l'SVM, via Platt: probability=True)."""
    p = dict(params)
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=p.get("C", 1.0), max_iter=5000))
    if name == "svm":
        gamma = p["gamma"] if "gamma" in p else p.get("gamma_f", 1.0) / d
        return make_pipeline(StandardScaler(), SVC(C=p.get("C", 10), gamma=gamma, probability=True, random_state=seed))
    if name == "random_forest":
        return RandomForestClassifier(p.get("n_estimators", 300), max_features=p.get("max_features", "sqrt"),
                                      min_samples_leaf=p.get("min_samples_leaf", 1), random_state=seed, n_jobs=-1)
    if name == "gnb":
        return GaussianNB()
    if name == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=p.get("n_neighbors", 5)))
    raise ValueError(name)


# ----------------------------------------------------------------------------------- preparació
def artifact_dir(cfg, vfp):
    return paths(cfg)["artifacts"] / vfp


def prepare(cfg=None, force=False, verbose=True):
    """Carrega el model final compartit i prepara només els vectors del catàleg (sense entrenar models)."""
    cfg = validate_config(cfg or current_config())
    files, y, genres, split = get_dataset(cfg)
    tr = split["train"]
    train_files = [files[i] for i in tr]
    vfp = vocab_fingerprint(cfg, train_files)
    cfp = classifier_fingerprint(cfg, vfp)
    d = artifact_dir(cfg, vfp)
    d.mkdir(parents=True, exist_ok=True)
    say = print if verbose else (lambda *a, **k: None)
    bundle = _load_final_model(cfg)
    catalog_path = d / "cataleg_final.joblib"
    catalog_is_current = False
    if catalog_path.exists() and not force:
        catalog = joblib.load(catalog_path)
        catalog_matches_model = (
            catalog.get("vocab_fp") == vfp
            and catalog.get("classifier_fp") == cfp
            and catalog.get("files") == train_files
        )
        if catalog_matches_model:
            if np.asarray(catalog.get("H")).shape != (len(tr), cfg["KMEANS_K"]):
                raise RuntimeError("Les dimensions del catàleg no concorden amb les pistes de train i el model.")
            catalog_is_current = True
    if not catalog_is_current:
        say(f"[prepare] Carrego el model final i transformo {len(tr)} pistes de train per al catàleg...")
        tracks = get_tracks(cfg, train_files)
        catalog = dict(
            vocab_fp=vfp,
            classifier_fp=cfp,
            files=train_files,
            ids=[int(i) for i in tr],
            genre=y[tr].astype(int),
            genres=list(genres),
            H=histograms(tracks, bundle["dictionary"]),
        )
        joblib.dump(catalog, d / "cataleg_final.joblib", compress=3)
    say(f"[prepare] Model final reutilitzat; cap model s'ha entrenat. Catàleg: {d}")
    return vfp, cfp


def _load_final_model(cfg):
    """Carrega i valida l'artefacte compartit de W4/Classificador final."""
    path = Path(cfg["FINAL_MODEL_PATH"])
    if not path.is_file():
        raise FileNotFoundError(
            f"No existeix el model final {path}; executeu primer "
            "'W4/Classificador final/experiment.py --complete-existing'."
        )
    bundle = joblib.load(path)
    expected = {
        "feature": cfg["FEATURE_TYPE"],
        "n_fft": cfg["N_FFT"],
        "overlap": cfg["OVERLAP"],
        "k": cfg["KMEANS_K"],
        "model": cfg["CLASSIFIER"],
        "params": cfg["CLASSIFIER_PARAMS"],
    }
    found = {key: bundle["config"].get(key) for key in expected}
    if found != expected:
        raise RuntimeError(f"El model final no concorda amb la configuració del recomanador: {found} != {expected}")
    if bundle["kmeans"].n_clusters != cfg["KMEANS_K"]:
        raise RuntimeError("La mida del diccionari del model final no coincideix amb KMEANS_K.")
    if bundle["scaler_frames"].n_features_in_ != 20:
        raise RuntimeError("El scaler del model final no correspon als 20 coeficients MFCC.")
    return bundle


# ----------------------------------------------------------------------------------- funcions pures
def transform_repr(H, norm):
    """Representació de l'histograma per al càlcul de distàncies (idèntica per a catàleg i consulta).
    'l1': l'histograma ja normalitzat (suma 1) · 'l2': norma euclidiana 1 · 'sqrt': arrel quadrada (Hellinger)."""
    H = np.atleast_2d(np.asarray(H, dtype=np.float64))
    if norm == "l1":
        return H / np.maximum(H.sum(1, keepdims=True), 1e-12)
    if norm == "l2":
        return H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    if norm == "sqrt":
        return np.sqrt(H / np.maximum(H.sum(1, keepdims=True), 1e-12))
    raise ValueError(norm)


def similarity_matrix(Q, C, metric):
    """(similitud, distància) entre cada consulta (files de Q) i cada cançó del catàleg (files de C).
    cosine   : dist = 1 - cos(A,B);  similitud = 1 - dist (a [0,1] amb histogrames no negatius)
    euclidean: dist = ||A-B||;       similitud = 1/(1+dist)  (decreixent, a (0,1])
    La similitud és una puntuació de proximitat, NO una probabilitat."""
    if metric == "cosine":
        den = np.maximum(np.linalg.norm(Q, axis=1, keepdims=True) * np.linalg.norm(C, axis=1)[None, :], 1e-12)
        sim = np.clip((Q @ C.T) / den, -1.0, 1.0)
        return sim, 1.0 - sim
    if metric == "euclidean":
        d2 = (Q ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None, :] - 2 * Q @ C.T
        dist = np.sqrt(np.maximum(d2, 0.0))
        return 1.0 / (1.0 + dist), dist
    raise ValueError(metric)


def select_genres(proba, n_genres, threshold):
    """Gèneres candidats: sempre el més probable; cada un dels següents (fins a n_genres) només si P >= threshold.
    Es talla en el primer que no arriba al llindar (les probabilitats van en ordre decreixent)."""
    order = np.argsort(-np.asarray(proba), kind="stable")
    sel = [int(order[0])]
    for g in order[1:n_genres]:
        if threshold is None:
            raise RuntimeError("SECOND_GENRE_THRESHOLD és pendent: executeu 'python main.py validate' o fixeu-lo a la configuració.")
        if proba[g] >= threshold:
            sel.append(int(g))
        else:
            break
    return sel


def rank_candidates(sim, dist, cat_genre, proba, selected, alpha, scaling, k, exclude=None):
    """Ranking combinat d'UNA consulta. Score = alpha*Sim + (1-alpha)*P(gènere de la candidata | consulta).
    selected: gèneres candidats (None = tot el catàleg, sense classificador); exclude: màscara de cançons prohibides.
    Empats de score: es desfan per similitud i després per posició al catàleg (resultat determinista).
    Retorna (idx_catalog, sim, dist, p, score) de les k millors (menys si no hi ha prou candidates)."""
    mask = np.ones(len(cat_genre), dtype=bool) if selected is None else np.isin(cat_genre, selected)
    if exclude is not None:
        mask &= ~exclude
    idx = np.flatnonzero(mask)
    s, dd = sim[idx], dist[idx]
    s_used = s
    if scaling == "minmax":
        s_used = (s - s.min()) / max(s.max() - s.min(), 1e-12) if len(s) else s
    p = np.asarray(proba)[cat_genre[idx]]
    score = alpha * s_used + (1.0 - alpha) * p
    order = np.lexsort((-s, -score))[:k]                          # clau principal: -score; desempat: -similitud
    return idx[order], s[order], dd[order], p[order], score[order]


# ----------------------------------------------------------------------------------- recomanador
class Recommender:
    """Carrega els artefactes (vocabulari, classificador, catàleg) i recomana. NO entrena res.
    Comprova que els artefactes corresponen exactament a la configuració actual (si no, falla)."""

    def __init__(self, cfg=None, use_tuned=None, verbose=True):
        self.cfg = validate_config(cfg or current_config())
        files, y, genres, split = get_dataset(self.cfg)
        self.files, self.y, self.genres, self.split = files, y, genres, split
        train_files = [files[i] for i in split["train"]]
        self.vfp = vocab_fingerprint(self.cfg, train_files)
        self.cfp = classifier_fingerprint(self.cfg, self.vfp)
        d = artifact_dir(self.cfg, self.vfp)
        catalog_path = d / "cataleg_final.joblib"
        prepare(self.cfg, verbose=verbose)
        bundle = _load_final_model(self.cfg)
        self.model = bundle["dictionary"]
        self.clf = bundle["classifier"]
        self.catalog = joblib.load(catalog_path)
        # ---- comprovacions de coherència entre el model compartit i el catàleg transformat ----
        if self.catalog["vocab_fp"] != self.vfp or self.catalog["classifier_fp"] != self.cfp:
            raise RuntimeError("El catàleg no correspon al model final ni a la configuració actual.")
        k = self.cfg["KMEANS_K"]
        if self.model[1].n_clusters != k or self.catalog["H"].shape[1] != k or self.clf.n_features_in_ != k:
            raise RuntimeError("Dimensions inconsistents entre vocabulari, catàleg i classificador.")
        if self.catalog["files"] != train_files:
            raise RuntimeError("El catàleg no coincideix amb el train de la partició actual.")
        if not np.array_equal(self.clf.classes_, np.arange(len(genres))):
            raise RuntimeError("Les classes del classificador no són 0..G-1.")
        expected_trainval = [files[i] for i in np.concatenate((split["train"], split["val"]))]
        if bundle["trainval_files"] != expected_trainval:
            raise RuntimeError("El model final no s'ha ajustat amb el train+validation de la partició actual.")
        self.cat_genre = np.asarray(self.catalog["genre"])
        self._repr_cache = {}
        self.tuned = None
        if self.cfg["USE_TUNED_PARAMS"] if use_tuned is None else use_tuned:
            self._apply_tuned(verbose)

    # ---- paràmetres ajustats a validation ----
    def _apply_tuned(self, verbose=True):
        p = paths(self.cfg)["results"] / "config_final.json"
        if not p.exists():
            return
        fin = json.loads(p.read_text())
        if fin.get("vocab_fp") != self.vfp or fin.get("classifier_fp") != self.cfp:
            if verbose:
                print("[AVÍS] results/config_final.json és d'una altra configuració (vocabulari/classificador): s'ignora.")
            return
        for k in ("SECOND_GENRE_THRESHOLD", "ALPHA", "DISTANCE_METRIC", "BOAW_NORM", "SIMILARITY_SCALING"):
            self.cfg[k] = fin[k]
        self.tuned = fin

    # ---- entrada ----
    def check_audio(self, path):
        """Comprova que el fitxer es pot llegir. Errors de lectura, NaN/Inf, senyal buit/silenciós -> ValueError.
        Durada, freqüència i canals diferents només avisen (librosa remostreja i fa mono, i l'histograma és normalitzat)."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        reasons = inspect_audio(path)
        fatal = [r for r in reasons if r.startswith(("Error", "Sense mostres", "NaN", "Senyal"))]
        if fatal:
            raise ValueError(f"No es pot processar {path.name}: {'; '.join(fatal)}")
        return [r for r in reasons if r not in fatal]

    def histogram_from_audio(self, path):
        """Àudio -> histograma BoAW amb EXACTAMENT el pipeline del catàleg: mateixes característiques (n_mfcc=20,
        n_mels per defecte, n_fft, hop), mateix StandardScaler + K-Means de TRAIN, mateixa normalització L1."""
        if self.cfg["FEATURE_TYPE"] == "img":
            raise ValueError("FEATURE_TYPE='img' no permet cançons noves: les imatges són d'espectrogrames de Kaggle, "
                             "no es calculen a partir de l'àudio. Useu 'mfcc' o 'mel'.")
        self.check_audio(path)
        f, n_fft = self.cfg["FEATURE_TYPE"], self.cfg["N_FFT"]
        hop = hop_from_overlap(n_fft, self.cfg["OVERLAP"])
        track = _audio_one(str(path), f, 20, default_n_mels(f, n_fft), n_fft, hop)
        H = histograms([track], self.model)[0]
        assert H.shape == (self.cfg["KMEANS_K"],) and abs(H.sum() - 1) < 1e-9
        return H

    def predict_proba(self, H):
        """Probabilitats dels G gèneres (vector que suma 1), ordenat com self.genres."""
        pr = np.zeros(len(self.genres))
        pr[self.clf.classes_] = self.clf.predict_proba(np.atleast_2d(H))[0]
        return pr

    def cat_repr(self, norm):
        if norm not in self._repr_cache:
            self._repr_cache[norm] = transform_repr(self.catalog["H"], norm)
        return self._repr_cache[norm]

    # ---- recomanació ----
    def recommend_vector(self, H, name="<consulta>", exclude_files=(), proba=None, **over):
        """Recomana a partir d'un histograma BoAW. `over` substitueix temporalment k, alpha, threshold, n_genres,
        metric, norm, scaling. exclude_files: noms (basename) de fitxers del catàleg que no es poden recomanar."""
        c = self.cfg
        k = over.get("k", c["N_RECOMMENDATIONS"]); alpha = over.get("alpha", c["ALPHA"])
        thr = over.get("threshold", c["SECOND_GENRE_THRESHOLD"]); ng = over.get("n_genres", c["N_GENRES"])
        metric = over.get("metric", c["DISTANCE_METRIC"]); norm = over.get("norm", c["BOAW_NORM"])
        scaling = over.get("scaling", c["SIMILARITY_SCALING"])
        H = np.asarray(H, dtype=np.float64)
        if H.shape != (c["KMEANS_K"],):
            raise ValueError(f"El vector ha de tenir {c['KMEANS_K']} dimensions, en té {H.shape}")
        proba = self.predict_proba(H) if proba is None else np.asarray(proba)
        selected = select_genres(proba, ng, thr)
        ex = np.array([Path(f).name in set(exclude_files) for f in self.catalog["files"]])
        sim, dist = similarity_matrix(transform_repr(H, norm), self.cat_repr(norm), metric)
        idx, s, dd, p, score = rank_candidates(sim[0], dist[0], self.cat_genre, proba, selected, alpha, scaling, k, ex)
        order = np.argsort(-proba, kind="stable")
        recs = [dict(rank=i + 1, id=self.catalog["ids"][j], file=self.catalog["files"][j],
                     genre=self.genres[self.cat_genre[j]], similarity=float(s[i]), distance=float(dd[i]),
                     genre_proba=float(p[i]), score=float(score[i])) for i, j in enumerate(idx)]
        return dict(query=name, top_genre=self.genres[order[0]],
                    proba={self.genres[g]: float(proba[g]) for g in order},
                    selected_genres=[self.genres[g] for g in selected], second_genre_added=len(selected) > 1,
                    params=dict(k=k, alpha=alpha, threshold=thr, n_genres=ng, metric=metric, norm=norm, scaling=scaling),
                    n_candidates=int(((np.isin(self.cat_genre, selected)) & ~ex).sum()), recommendations=recs)

    def recommend_audio(self, path, **over):
        """Recomana a partir d'un fitxer d'àudio. Si el fitxer és al catàleg (train), no es recomana a si mateix."""
        path = Path(path)
        H = self.histogram_from_audio(path)
        return self.recommend_vector(H, name=path.name, exclude_files={path.name}, **over)


def format_result(res, max_genres=4):
    """Text llegible del resultat (format de l'enunciat). El «score» és una puntuació de ranking, no una probabilitat."""
    L = [f"CANÇÓ D'ENTRADA: {res['query']}", "", "Predicció:"]
    L += [f"- {g}: {p:.0%}" for g, p in list(res["proba"].items())[:max_genres]]
    L += ["", "Gèneres seleccionats:"] + [f"- {g}" for g in res["selected_genres"]]
    L.append(f"(segon gènere {'incorporat' if res['second_genre_added'] else 'NO incorporat'}; "
             f"llindar T={res['params']['threshold']}, ALPHA={res['params']['alpha']})")
    L += ["", "RECOMANACIONS:", ""]
    for r in res["recommendations"]:
        L += [f"{r['rank']}. {r['file']}  [{r['genre']}]", f"   Similitud: {r['similarity']:.1%}  (distància {r['distance']:.3f})",
              f"   Confiança {r['genre']}: {r['genre_proba']:.1%}", f"   Score: {r['score']:.1%}"]
    L += ["", "Nota: similitud i score són puntuacions de ranking; no són la probabilitat que la cançó t'agradi."]
    return "\n".join(L)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Recomanador W4 amb el model final ja entrenat.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="prepara el catàleg sense entrenar el model")
    commands.add_parser("validate", help="ajusta els paràmetres del recomanador només amb validation")
    recommend = commands.add_parser("recommend", help="recomana cançons per a un àudio")
    recommend.add_argument("audio", nargs="?", help="ruta a l'àudio d'entrada")
    recommend.add_argument("--test-index", type=int, help="índex d'una pista del split test")
    recommend.add_argument("-k", type=int, help="nombre de cançons recomanades")
    recommend.add_argument("--json", action="store_true", help="retorna el resultat en JSON")
    commands.add_parser("evaluate", help="avalua les recomanacions sobre test; executar al final")
    commands.add_parser("info", help="mostra configuració, partició i estat del model")
    args = parser.parse_args(argv)
    cfg = validate_config(current_config())
    if args.command == "prepare":
        prepare(cfg)
        return
    if args.command == "validate":
        import avaluacio

        recommender = Recommender(cfg, use_tuned=False)
        avaluacio.validate(recommender)
        return
    if args.command == "evaluate":
        import avaluacio

        recommender = Recommender(cfg)
        avaluacio.evaluate_test(recommender)
        return
    if args.command == "info":
        files, _, genres, split = get_dataset(cfg)
        bundle_path = Path(cfg["FINAL_MODEL_PATH"])
        print(json.dumps({
            "model_path": str(bundle_path),
            "model_exists": bundle_path.is_file(),
            "partition_counts": {name: len(indices) for name, indices in split.items()},
            "genres": list(genres),
            "recommender_results": str(paths(cfg)["results"]),
        }, indent=2, ensure_ascii=False))
        return
    if bool(args.audio) == (args.test_index is not None):
        parser.error("indiqueu un fitxer d'àudio o --test-index N")

    recommender = Recommender(cfg)
    overrides = {"k": args.k} if args.k is not None else {}
    if recommender.cfg["SECOND_GENRE_THRESHOLD"] is None:
        overrides["n_genres"] = 1
    if args.test_index is not None:
        from avaluacio import QuerySet

        queries = QuerySet(recommender, "test")
        if not 0 <= args.test_index < len(queries.files):
            parser.error(f"--test-index ha d'estar entre 0 i {len(queries.files) - 1}")
        file_name = queries.files[args.test_index]
        result = recommender.recommend_vector(
            queries.H[args.test_index],
            name=file_name,
            exclude_files={Path(file_name).name},
            **overrides,
        )
    else:
        try:
            result = recommender.recommend_audio(args.audio, **overrides)
        except (ValueError, FileNotFoundError) as error:
            parser.error(str(error))
    print(json.dumps(result, indent=2, ensure_ascii=False) if args.json else format_result(result))


if __name__ == "__main__":
    main()
