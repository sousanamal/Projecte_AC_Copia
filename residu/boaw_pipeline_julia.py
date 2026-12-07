import pickle
from collections import Counter
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import StandardScaler

# ============================================================
# CONSTANTS DE NETEJA
# ============================================================

EXPECTED_SR = 22050
EXPECTED_CHANNELS = 1

MIN_DURATION = 25.0
MAX_DURATION = 35.0

# Llindars per detectar àudios silenciosos o pràcticament constants
RMS_THRESHOLD = 1e-8
VAR_THRESHOLD = 1e-12


# ============================================================
# 1. NETEJA I ESTUDI PRELIMINAR DEL DATASET
# ============================================================

def list_genres(data_dir: Path) -> list:
    """Retorna la llista ordenada de gèneres (subcarpetes de data_dir)."""
    return sorted(p.name for p in data_dir.iterdir() if p.is_dir())


def inspect_audio(wav_path: Path):
    """
    Comprova un únic fitxer .wav sense modificar-lo ni re-mostrejar-lo.
    Retorna: (info, reasons, warnings)
      - info: dict amb duration, sr, channels, peak, rms, variance
      - reasons: motius de descart (llista buida => fitxer vàlid)
      - warnings: avisos que no impliquen descart
    """
    reasons, warnings = [], []
    info = {
        "duration": np.nan, "sr": np.nan, "channels": np.nan,
        "peak": np.nan, "rms": np.nan, "variance": np.nan,
    }

    try:
        # always_2d=True: shape = (nombre de mostres, nombre de canals)
        audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    except Exception as e:
        # Error d'obertura, lectura o decodificació (p. ex. fitxer corrupte)
        reasons.append(f"Error de lectura/decodificació: {e}")
        return info, reasons, warnings

    n_samples, n_channels = audio.shape
    duration = n_samples / sr if sr > 0 else 0
    info.update(duration=duration, sr=sr, channels=n_channels)

    # Longitud
    if n_samples == 0:
        reasons.append("Fitxer sense mostres d'àudio")
    elif duration < MIN_DURATION or duration > MAX_DURATION:
        reasons.append(
            f"Durada anormal: {duration:.2f} s "
            f"(esperat entre {MIN_DURATION} i {MAX_DURATION} s)"
        )

    # Freqüència de mostreig
    if sr != EXPECTED_SR:
        reasons.append(f"Freqüència de mostreig incorrecta: {sr} Hz")

    # Canals
    if n_channels != EXPECTED_CHANNELS:
        reasons.append(f"Nombre de canals incorrecte: {n_channels}")

    # NaN / Inf
    finite = bool(np.isfinite(audio).all())
    if not finite:
        reasons.append("Presència de NaN o Inf")

    # Estadístiques d'amplitud (només si hi ha mostres i són finites)
    if n_samples > 0 and finite:
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio ** 2)))
        variance = float(np.var(audio))
        info.update(peak=peak, rms=rms, variance=variance)

        if rms < RMS_THRESHOLD:
            reasons.append(f"Senyal silenciós o pràcticament nul (RMS={rms:.2e})")

        if variance < VAR_THRESHOLD:
            reasons.append(
                f"Senyal constant o gairebé constant (variància={variance:.2e})"
            )

        # Sospitós, però no descarta el fitxer automàticament
        if peak > 1.0:
            warnings.append(f"Pic superior a 1.0 (peak={peak:.4f})")

    return info, reasons, warnings


def clean_dataset(data_dir: Path, verbose: bool = True):
    """
    Recorre tot el dataset i classifica cada fitxer com a vàlid o descartat.
    Retorna: (valid_files, discarded_files, stats, genres)
    """
    genres = list_genres(data_dir)
    valid_files, discarded_files, stats = [], [], []

    for genre_idx, genre in enumerate(genres):
        for wav_path in sorted((data_dir / genre).glob("*.wav")):
            info, reasons, warnings = inspect_audio(wav_path)

            if verbose:
                for w in warnings:
                    print(f"[AVÍS] {wav_path.name}: {w}")

            entry = {"path": wav_path, "genre": genre, "genre_idx": genre_idx}

            if reasons:
                discarded_files.append({**entry, "reasons": reasons})
            else:
                valid_files.append(entry)

            # Només guardem estadístiques dels fitxers que s'han pogut llegir
            if np.isfinite(info["duration"]):
                stats.append({
                    "file": wav_path.name,
                    "genre": genre,
                    "valid": not reasons,
                    **info,
                })

    return valid_files, discarded_files, stats, genres


# ------------------------------------------------------------
# Informes de l'estudi preliminar
# ------------------------------------------------------------

def print_initial_inventory(data_dir: Path):
    print("=" * 70)
    print("ESTUDI PRELIMINAR I NETEJA DEL DATASET GTZAN")
    print("=" * 70)

    files_per_genre = Counter()
    genres = list_genres(data_dir)
    for genre in genres:
        files_per_genre[genre] = len(list((data_dir / genre).glob("*.wav")))

    print("\n[1] NOMBRE DE FITXERS INICIALS")
    for genre in genres:
        print(f"{genre:12s}: {files_per_genre[genre]:4d} fitxers")
    print(f"TOTAL inicial: {sum(files_per_genre.values())}")


def print_duration_report(stats: list, genres: list):
    print("\n" + "=" * 70)
    print("[2] DISTRIBUCIÓ DE DURADES")
    print("=" * 70)

    valid_stats = [s for s in stats if s["valid"]]
    durations = np.array([s["duration"] for s in valid_stats])

    if len(durations) > 0:
        print("\nDurades globals (fitxers vàlids):")
        print(f"  Mínim:                {durations.min():.2f} s")
        print(f"  Màxim:                {durations.max():.2f} s")
        print(f"  Mitjana:              {durations.mean():.2f} s")
        print(f"  Desviació estàndard:  {durations.std():.2f} s")

    print("\nDurades per gènere:")
    for genre in genres:
        d = np.array([s["duration"] for s in valid_stats if s["genre"] == genre])
        if len(d) > 0:
            print(
                f"{genre:12s}: min={d.min():.2f}s | max={d.max():.2f}s | "
                f"mean={d.mean():.2f}s | std={d.std():.2f}s | n={len(d)}"
            )
        else:
            print(f"{genre:12s}: no hi ha fitxers vàlids")


def print_format_report(stats: list):
    print("\n" + "=" * 70)
    print("[3] FREQÜÈNCIES DE MOSTREIG I CANALS")
    print("=" * 70)

    sr_counts = Counter(s["sr"] for s in stats)
    channel_counts = Counter(s["channels"] for s in stats)

    print("\nFreqüències de mostreig trobades:")
    for sr_value, count in sorted(sr_counts.items()):
        print(f"  {sr_value} Hz: {count} fitxers")

    print("\nNombre de canals trobats:")
    for ch, count in sorted(channel_counts.items()):
        print(f"  {int(ch)} canal(s): {count} fitxers")

    print(f"\nFreqüència uniforme? {len(sr_counts) == 1}")
    print(f"Canals uniformes? {len(channel_counts) == 1}")


def print_amplitude_report(stats: list):
    print("\n" + "=" * 70)
    print("[4] ESTADÍSTIQUES D'AMPLITUD")
    print("=" * 70)

    valid_stats = [
        s for s in stats
        if s["valid"] and np.isfinite(s["peak"]) and np.isfinite(s["rms"])
    ]
    if not valid_stats:
        return

    peaks = np.array([s["peak"] for s in valid_stats])
    rms_values = np.array([s["rms"] for s in valid_stats])

    print("\nPeak global:")
    print(f"  Mínim: {peaks.min():.6f}")
    print(f"  Màxim: {peaks.max():.6f}")
    print(f"  Mitjana: {peaks.mean():.6f}")

    print("\nRMS global:")
    print(f"  Mínim: {rms_values.min():.6f}")
    print(f"  Màxim: {rms_values.max():.6f}")
    print(f"  Mitjana: {rms_values.mean():.6f}")


def print_discarded_report(discarded_files: list):
    print("\n" + "=" * 70)
    print("[5] FITXERS DESCARTATS")
    print("=" * 70)

    if not discarded_files:
        print("No s'ha descartat cap fitxer.")
        return

    for item in discarded_files:
        print(f"\n{item['path']}")
        for reason in item["reasons"]:
            print(f"  - {reason}")


def print_final_summary(valid_files: list, discarded_files: list, genres: list):
    valid_per_genre = Counter(item["genre"] for item in valid_files)
    discarded_per_genre = Counter(item["genre"] for item in discarded_files)

    print("\n" + "=" * 70)
    print("[6] RESUM FINAL")
    print("=" * 70)

    print(f"Total inicial:    {len(valid_files) + len(discarded_files)}")
    print(f"Total descartats: {len(discarded_files)}")
    print(f"Total vàlids:     {len(valid_files)}")

    print("\nFitxers vàlids per gènere:")
    for genre in genres:
        print(
            f"{genre:12s}: {valid_per_genre[genre]:3d} vàlids | "
            f"{discarded_per_genre[genre]:3d} descartats"
        )


def run_preliminary_study(data_dir: Path):
    """Executa la neteja i imprimeix tots els informes. Retorna els resultats."""
    print_initial_inventory(data_dir)
    valid_files, discarded_files, stats, genres = clean_dataset(data_dir)
    print_duration_report(stats, genres)
    print_format_report(stats)
    print_amplitude_report(stats)
    print_discarded_report(discarded_files)
    print_final_summary(valid_files, discarded_files, genres)
    return valid_files, discarded_files, stats, genres


# ============================================================
# 2. EXTRACCIÓ DE CARACTERÍSTIQUES (MFCC)
# ============================================================

def extract_features(
    data_dir: Path,
    cache_path: Path,
    n_mfcc: int = 20,
    force_recompute: bool = False,
    verbose: bool = True,
):
    """
    Punt 1: Neteja el dataset (descartant els fitxers que no superen les
    comprovacions) i extreu els MFCC dels fitxers vàlids, o els carrega des
    de la memòria cau en disc.
    Retorna: (X_tracks, y_tracks, genres)
    """
    if cache_path.exists() and not force_recompute:
        print(f"Carregant característiques desades des de '{cache_path}'...")
        with open(cache_path, "rb") as f:
            data = pickle.load(f)
        return data["X_tracks"], data["y_tracks"], data["genres"]

    # Neteja automàtica: substitueix l'exclusió manual de fitxers concrets
    valid_files, discarded_files, _, genres = clean_dataset(data_dir, verbose=verbose)

    if discarded_files:
        print(f"S'han descartat {len(discarded_files)} fitxers:")
        for item in discarded_files:
            print(f"  - {item['path'].name}: {'; '.join(item['reasons'])}")

    print("Extraient característiques MFCC dels arxius .wav (això trigarà uns minuts)...")
    X_tracks, y_tracks = [], []

    for item in valid_files:
        y_audio, sr = librosa.load(item["path"], sr=EXPECTED_SR, duration=30.0)
        mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=n_mfcc)

        # (n_frames, n_mfcc) en float32 per ocupar la meitat d'espai en disc
        X_tracks.append(mfcc.T.astype(np.float32))
        y_tracks.append(item["genre_idx"])

    y_tracks = np.array(y_tracks)

    # Desem el resultat en disc per a futures execucions
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump({"X_tracks": X_tracks, "y_tracks": y_tracks, "genres": genres}, f)
    print(f"Característiques desades correctament a '{cache_path}'.")

    return X_tracks, y_tracks, genres


# ============================================================
# 3. DICCIONARI ACÚSTIC I BAG OF AUDIO WORDS
# ============================================================

def create_dictionary(X_train_tracks: list, k: int = 10, random_state: int = 42):
    """
    Punt 2: Estandarditza els frames d'entrenament i crea el diccionari acústic amb K-Means.
    Retorna: (scaler, kmeans)
    """
    print(f"Creant diccionari acústic amb K-Means (k={k})...")
    train_frames = np.vstack(X_train_tracks)

    scaler = StandardScaler()
    train_frames_scaled = scaler.fit_transform(train_frames)

    kmeans = MiniBatchKMeans(n_clusters=k, random_state=random_state, batch_size=4096)
    kmeans.fit(train_frames_scaled)

    return scaler, kmeans


def build_boaw(
    X_train_tracks: list,
    X_test_tracks: list,
    scaler: StandardScaler,
    kmeans: MiniBatchKMeans,
):
    """
    Punt 3: Transforma les llistes de frames de Train i Test en histogrames Bag of Audio Words.
    Retorna: (X_train_boaw, X_test_boaw)
    """
    print("Construint histogrames Bag of Audio Words...")
    k = kmeans.n_clusters

    def _tracks_to_histograms(tracks_list):
        boaw_matrix = []
        for track_frames in tracks_list:
            scaled = scaler.transform(track_frames)
            words = kmeans.predict(scaled)
            hist, _ = np.histogram(words, bins=np.arange(k + 1), density=True)
            boaw_matrix.append(hist)
        return np.array(boaw_matrix)

    X_train_boaw = _tracks_to_histograms(X_train_tracks)
    X_test_boaw = _tracks_to_histograms(X_test_tracks)

    return X_train_boaw, X_test_boaw


if __name__ == "__main__":
    DATA_DIR = Path("data/genres_original")

    # Estudi preliminar (opcional): imprimeix tots els informes
    run_preliminary_study(DATA_DIR)

    # Extracció de MFCC només dels fitxers que superen la neteja
    X_tracks, y_tracks, genres = extract_features(
        DATA_DIR, cache_path=Path("cache/mfcc_features.pkl")
    )