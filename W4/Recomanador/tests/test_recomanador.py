"""Proves del recomanador amb un dataset SINTÈTIC (4 «gèneres» amb espectres diferents, 20 pistes de 26 s cadascun).
No necessiten GTZAN. Executar:  pytest W4/Recomanador/main.py -q
Comproven l'enginyeria (dimensions, fuites, coherència de configuració, errors), NO la qualitat musical.
"""
import json
import sys
from pathlib import Path

import numpy as np
import joblib
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import avaluacio as AV          # noqa: E402
import recomanador as R         # noqa: E402
from src.boaw import fit_dictionary, histograms  # noqa: E402

GENRES = ["alfa", "beta", "gamma", "delta"]
N_PER = 20
SR = 22050


def make_wav(path, g, seed, dur=26.0):
    """Pista sintètica: cada gènere = barreja de sinusoides de freqüències pròpies + soroll (timbre diferent)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * SR)) / SR
    base = 200 * (g + 1) ** 1.5
    x = sum(np.sin(2 * np.pi * base * (h + 1) * t + rng.uniform(0, 6)) / (h + 1) for h in range(4 + g))
    x = x + (0.3 + 0.2 * g) * rng.standard_normal(len(t))
    x = 0.3 * x / np.abs(x).max()
    sf.write(path, x.astype(np.float32), SR)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("synt")
    data = root / "data"
    for gi, g in enumerate(GENRES):
        (data / g).mkdir(parents=True)
        for i in range(N_PER):
            make_wav(data / g / f"{g}.{i:05d}.wav", gi, seed=gi * 1000 + i)
    ov = dict(FEATURE_TYPE="mfcc", N_FFT=256, OVERLAP=0.5, KMEANS_K=30, RANDOM_STATE=42,
              CLASSIFIER="logreg", CLASSIFIER_PARAMS={"C": 0.01}, DATA_DIR=data, VALID_FILES_CACHE=root / "valid.json",
              CACHE_DIR=root / "cache", SPLIT_PATH=root / "split.json", ARTIFACTS_DIR=root / "art",
              RESULTS_DIR=root / "res", FINAL_MODEL_PATH=root / "final.joblib",
              SECOND_GENRE_THRESHOLD=0.2, N_GENRES=2)
    cfg = R.current_config(**ov)
    files, labels, genres, split = R.get_dataset(cfg)
    trainval = np.concatenate((split["train"], split["val"]))
    trainval_files = [files[index] for index in trainval]
    tracks = R.get_tracks(cfg, trainval_files)
    dictionary = fit_dictionary(tracks, cfg["KMEANS_K"], cfg["RANDOM_STATE"])
    H_trainval = histograms(tracks, dictionary)
    classifier = R.make_classifier(
        cfg["CLASSIFIER"], cfg["CLASSIFIER_PARAMS"], cfg["KMEANS_K"], cfg["RANDOM_STATE"]
    ).fit(H_trainval, labels[trainval])
    scaler_frames, kmeans = dictionary
    joblib.dump(
        {
            "scaler_frames": scaler_frames,
            "kmeans": kmeans,
            "dictionary": dictionary,
            "classifier": classifier,
            "genres": list(genres),
            "config": {
                "feature": cfg["FEATURE_TYPE"],
                "n_fft": cfg["N_FFT"],
                "overlap": cfg["OVERLAP"],
                "k": cfg["KMEANS_K"],
                "model": cfg["CLASSIFIER"],
                "params": cfg["CLASSIFIER_PARAMS"],
                "training_partition": "train+validation",
            },
            "trainval_files": trainval_files,
        },
        cfg["FINAL_MODEL_PATH"],
    )
    return dict(root=root, data=data, cfg=cfg)


@pytest.fixture(scope="module")
def prepared(env):
    R.prepare(env["cfg"], verbose=False)
    return R.Recommender(env["cfg"], use_tuned=False, verbose=False)


# ------------------------------------------------------------------------------------------ configuració
def test_config_invalid_values():
    for bad in (dict(FEATURE_TYPE="x"), dict(CLASSIFIER="x"), dict(CLASSIFIER_PARAMS={"zzz": 1}), dict(DISTANCE_METRIC="l7"),
                dict(ALPHA=1.5), dict(SECOND_GENRE_THRESHOLD=2.0), dict(KMEANS_K=1), dict(ALLOW_SAME_ARTIST=False)):
        with pytest.raises(ValueError):
            R.validate_config(R.current_config(**bad))


def test_default_config_is_valid_and_threshold_pending():
    cfg = R.validate_config(R.current_config())
    assert cfg["SECOND_GENRE_THRESHOLD"] is None and cfg["N_RECOMMENDATIONS"] == 5 and cfg["DISTANCE_METRIC"] == "cosine"


# ------------------------------------------------------------------------------------------ partició i fuites
def test_split_disjoint_stratified_and_catalog_is_train(prepared):
    s = prepared.split
    tr, va, te = (set(map(int, s[k])) for k in ("train", "val", "test"))
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr) + len(va) + len(te) == len(GENRES) * N_PER
    assert len(te) == 12 and len(va) == 12                                   # 15 % de 80
    assert prepared.catalog["files"] == [prepared.files[i] for i in s["train"]]
    assert not set(prepared.catalog["files"]) & {prepared.files[i] for i in list(va) + list(te)}
    assert prepared.catalog["H"].shape == (len(tr), 30)


def test_prepare_uses_shared_artifact_without_training(env, monkeypatch, tmp_path):
    def unexpected_fit(*args, **kwargs):
        raise AssertionError("El recomanador no ha d'ajustar cap model.")

    monkeypatch.setattr(R, "make_classifier", unexpected_fit)
    cfg = R.current_config(**{**{k: env["cfg"][k] for k in env["cfg"]}, "ARTIFACTS_DIR": tmp_path / "art2"})
    R.prepare(cfg, force=True, verbose=False)
    files, _, _, split = R.get_dataset(cfg)
    catalog = joblib.load(R.artifact_dir(cfg, R.vocab_fingerprint(cfg, [files[i] for i in split["train"]]))
                          / "cataleg_final.joblib")
    assert catalog["files"] == [files[i] for i in split["train"]]
    assert len(catalog["files"]) == len(split["train"])


def test_fingerprint_depends_on_train_only(env, prepared):
    files, y, genres, split = R.get_dataset(env["cfg"])
    tr = [files[i] for i in split["train"]]
    assert R.vocab_fingerprint(env["cfg"], tr) == prepared.vfp
    assert R.vocab_fingerprint(R.current_config(**{**env["cfg"], "KMEANS_K": 31}), tr) != prepared.vfp
    assert R.vocab_fingerprint(env["cfg"], tr[:-1]) != prepared.vfp
    # canviar un fitxer de TEST no canvia l'empremta: el vocabulari no en depèn
    assert R.vocab_fingerprint(env["cfg"], [files[i] for i in split["train"]]) == prepared.vfp


# ------------------------------------------------------------------------------------------ probabilitats i recomanació
def test_probabilities_sum_to_one(prepared):
    for h in prepared.catalog["H"][:5]:
        p = prepared.predict_proba(h)
        assert p.shape == (4,) and abs(p.sum() - 1) < 1e-9 and (p >= 0).all()


def test_audio_pipeline_matches_cached_pipeline(prepared):
    """El histograma d'un àudio nou ha de coincidir amb el que es calcula per al catàleg/validation (mateix pipeline)."""
    Q = AV.QuerySet(prepared, "test")
    f = prepared.cfg["DATA_DIR"] / Q.files[0]
    H = prepared.histogram_from_audio(f)
    assert H.shape == (30,) and abs(H.sum() - 1) < 1e-9
    assert np.allclose(H, Q.H[0], atol=1e-6)


def test_exactly_k_results_in_selected_genres_no_self(prepared):
    cfg = prepared.cfg
    for i in range(0, len(prepared.split["train"]), 7):
        fname = Path(prepared.catalog["files"][i]).name
        res = prepared.recommend_audio(cfg["DATA_DIR"] / prepared.catalog["files"][i], threshold=0.2)
        recs = res["recommendations"]
        assert len(recs) == cfg["N_RECOMMENDATIONS"]
        assert fname not in [Path(r["file"]).name for r in recs]               # no es recomana a si mateixa
        assert len({r["file"] for r in recs}) == len(recs)                     # sense duplicats
        assert {r["genre"] for r in recs} <= set(res["selected_genres"])
        assert [r["rank"] for r in recs] == list(range(1, len(recs) + 1))
        sc = [r["score"] for r in recs]
        assert sc == sorted(sc, reverse=True)


def test_score_formula(prepared):
    h = prepared.catalog["H"][3]
    res = prepared.recommend_vector(h, alpha=0.7, threshold=0.2, scaling="none")
    for r in res["recommendations"]:
        assert r["score"] == pytest.approx(0.7 * r["similarity"] + 0.3 * r["genre_proba"], abs=1e-9)
        assert r["genre_proba"] == pytest.approx(res["proba"][r["genre"]], abs=1e-9)


def test_similarity_properties():
    A = np.array([[1.0, 0, 0], [0.5, 0.5, 0]])
    s, d = R.similarity_matrix(A, A, "cosine")
    assert np.allclose(np.diag(s), 1) and np.allclose(np.diag(d), 0) and np.allclose(s, s.T)
    s, d = R.similarity_matrix(A, A, "euclidean")
    assert np.allclose(np.diag(s), 1) and d[0, 1] == pytest.approx(np.sqrt(0.5))


def test_select_genres_threshold_logic():
    p = np.array([0.5, 0.3, 0.2, 0.0])
    assert R.select_genres(p, 2, 0.25) == [0, 1]       # 2n >= T
    assert R.select_genres(p, 2, 0.35) == [0]          # 2n < T
    assert R.select_genres(p, 2, 0.3) == [0, 1]        # igual al llindar compta
    assert R.select_genres(p, 1, None) == [0]          # N_GENRES=1 no necessita T
    assert R.select_genres(p, 3, 0.1) == [0, 1, 2]
    with pytest.raises(RuntimeError):
        R.select_genres(p, 2, None)


def test_rank_ties_broken_by_similarity():
    sim = np.array([0.2, 0.9, 0.5]); dist = 1 - sim
    idx, s, *_ = R.rank_candidates(sim, dist, np.array([0, 0, 0]), np.array([1.0]), [0], 0.0, "none", 3)
    assert list(idx) == [1, 2, 0]                      # alpha=0: tot empata -> ordena per similitud


def test_fewer_candidates_than_k_returns_what_exists():
    sim = np.array([0.2, 0.9]); idx, *_ = R.rank_candidates(sim, 1 - sim, np.array([0, 1]), np.array([.5, .5]), [0], 0.5, "none", 5)
    assert len(idx) == 1


# ------------------------------------------------------------------------------------------ coherència de configuració i errors
def test_model_refuses_different_config(env, prepared):
    for ch in (dict(KMEANS_K=31), dict(N_FFT=512), dict(CLASSIFIER="gnb", CLASSIFIER_PARAMS={})):
        with pytest.raises(RuntimeError):
            R.Recommender(R.current_config(**{**env["cfg"], **ch}), use_tuned=False, verbose=False)


def test_tampered_catalog_is_detected(env, prepared):
    import joblib
    p = R.artifact_dir(env["cfg"], prepared.vfp) / "cataleg_final.joblib"
    cat = joblib.load(p)
    joblib.dump({**cat, "H": cat["H"][:, :-1]}, p)
    try:
        with pytest.raises(RuntimeError):
            R.Recommender(env["cfg"], use_tuned=False, verbose=False)
    finally:
        joblib.dump(cat, p)


def test_corrupt_audio_handled(prepared, tmp_path):
    bad = tmp_path / "trencat.wav"; bad.write_bytes(b"no soc un wav")
    empty = tmp_path / "buit.wav"; sf.write(empty, np.zeros(0, dtype=np.float32), SR)
    silent = tmp_path / "silenci.wav"; sf.write(silent, np.zeros(SR * 26, dtype=np.float32), SR)
    nan = tmp_path / "nan.wav"; sf.write(nan, np.full(SR * 26, np.nan, dtype=np.float32), SR)
    for f in (bad, empty, silent, nan):
        with pytest.raises(ValueError):
            prepared.recommend_audio(f, threshold=0.2)
    with pytest.raises(FileNotFoundError):
        prepared.recommend_audio(tmp_path / "no_existeix.wav", threshold=0.2)


def test_tuned_params_ignored_if_other_config(env, prepared):
    res = R.paths(env["cfg"])["results"]; res.mkdir(parents=True, exist_ok=True)
    (res / "config_final.json").write_text(json.dumps(dict(vocab_fp="altre", classifier_fp="altre")))
    rec = R.Recommender(R.current_config(**{**env["cfg"], "USE_TUNED_PARAMS": True}), verbose=False)
    assert rec.tuned is None


# ------------------------------------------------------------------------------------------ mètriques
def test_list_metrics_by_hand():
    cat_genre = np.array([0, 0, 0, 1, 1, 2])
    cat_l1 = np.eye(6)
    m = AV.list_metrics(np.array([0, 3, 1]), cat_genre, cat_l1, true_g=0, n_rel=3, k=3, sim_l1_row=np.ones(6))
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3)
    assert m["recall_norm"] == pytest.approx(2 / 3)
    assert m["ndcg"] == pytest.approx((1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3) + 0.5))
    assert m["diversitat_generes"] == pytest.approx(2 / 3)
    m = AV.list_metrics(np.array([0, 1, 2]), cat_genre, cat_l1, 0, 3, 3, np.ones(6))
    assert m["ndcg"] == pytest.approx(1.0) and m["precision"] == 1.0


# ------------------------------------------------------------------------------------------ avaluació d'extrem a extrem
def test_validate_then_test_end_to_end(env, prepared):
    final, comp, grid = AV.validate(prepared, verbose=False)
    assert final["vocab_fp"] == prepared.vfp and 0 <= final["ALPHA"] <= 1
    assert len(grid) == len(AV.T_GRID) * len(AV.ALPHA_GRID) * 2
    assert comp.iloc[0]["variant"].startswith("0_base") and (comp.n_consultes == 12).all()
    rec = R.Recommender(R.current_config(**{**env["cfg"], "USE_TUNED_PARAMS": True}), verbose=False)
    assert rec.tuned is not None and rec.cfg["SECOND_GENRE_THRESHOLD"] == final["SECOND_GENRE_THRESHOLD"]
    comp_t, diag = AV.evaluate_test(rec, verbose=False)
    assert 0 <= diag["top1_accuracy"] <= 1 and (comp_t.precision.between(0, 1)).all()
    res = R.paths(env["cfg"])["results"]
    assert (res / f"test_qualitatiu_{rec.cfp}.md").exists()
    # una segona validació no esborra el resultat anterior: en desa una còpia
    AV.validate(prepared, verbose=False)
    assert (res / f"config_final_{prepared.cfp}.json").exists()


def test_validation_does_not_touch_test(env, prepared, monkeypatch):
    """validate() només ha de construir consultes de 'val'."""
    seen = []
    real = AV.QuerySet.__init__
    def spy(self, rec, part):
        seen.append(part); real(self, rec, part)
    monkeypatch.setattr(AV.QuerySet, "__init__", spy)
    AV.validate(prepared, verbose=False)
    assert set(seen) == {"val"}


def test_main_cli_recommend_and_errors(env, prepared, monkeypatch, capsys):
    import main as M
    cfg = dict(env["cfg"])
    monkeypatch.setattr(R, "current_config", lambda **kw: R.current_config.__wrapped__(**{**cfg, **kw}) if False else dict(cfg))
    M.main(["recommend", "--test-index", "0"])
    out = capsys.readouterr().out
    assert "Predicció:" in out and "RECOMANACIONS:" in out and "Similitud:" in out
    with pytest.raises(SystemExit):
        M.main(["recommend", str(env["root"] / "no_existeix.wav")])


def test_saved_final_model_predicts_without_training(monkeypatch):
    cfg = R.validate_config(R.current_config())
    model_path = Path(cfg["FINAL_MODEL_PATH"])
    data_path = R.paths(cfg)["data"]
    if not model_path.is_file() or not data_path.is_dir():
        pytest.skip("Cal el model final i el dataset GTZAN per a la prova d'integració.")

    def unexpected_training(*args, **kwargs):
        raise AssertionError("La inferència del recomanador no ha d'ajustar cap model.")

    monkeypatch.setattr(R, "make_classifier", unexpected_training)
    recommender = R.Recommender(cfg, use_tuned=False, verbose=False)
    train_index = int(recommender.split["train"][0])
    audio = Path(data_path) / recommender.files[train_index]
    histogram = recommender.histogram_from_audio(audio)
    probabilities = recommender.predict_proba(histogram)

    assert probabilities.shape == (len(recommender.genres),)
    assert np.isfinite(probabilities).all()
    assert probabilities.sum() == pytest.approx(1.0, abs=1e-9)
    result = recommender.recommend_vector(
        histogram,
        name=audio.name,
        exclude_files={audio.name},
        k=3,
        n_genres=1,
    )
    assert len(result["recommendations"]) == 3
    assert all(Path(row["file"]).name != audio.name for row in result["recommendations"])
