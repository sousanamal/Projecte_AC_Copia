import soundfile as sf
import numpy as np
from collections import Counter
from pathlib import Path

# ============================================================
# 1. ESTUDI PRELIMINAR I NETEJA AUTOMÀTICA DEL DATASET
# ============================================================

DATA_DIR = Path("data/genres_original")
GENRES = sorted([p.name for p in DATA_DIR.iterdir() if p.is_dir()])

EXPECTED_SR = 22050
EXPECTED_CHANNELS = 1

MIN_DURATION = 25.0
MAX_DURATION = 35.0

# Llindars per detectar àudios silenciosos o pràcticament constants
RMS_THRESHOLD = 1e-8
VAR_THRESHOLD = 1e-12

valid_files = []
discarded_files = []

# Estadístiques per a l'estudi preliminar
stats = []
files_per_genre = Counter()

print("=" * 70)
print("ESTUDI PRELIMINAR I NETEJA DEL DATASET GTZAN")
print("=" * 70)

# ------------------------------------------------------------
# 1.1. Inventari inicial del dataset
# ------------------------------------------------------------

for genre in GENRES:
    genre_files = sorted((DATA_DIR / genre).glob("*.wav"))
    files_per_genre[genre] = len(genre_files)

total_initial = sum(files_per_genre.values())

print("\n[1] NOMBRE DE FITXERS INICIALS")
for genre in GENRES:
    print(f"{genre:12s}: {files_per_genre[genre]:4d} fitxers")

print(f"TOTAL inicial: {total_initial}")


# ------------------------------------------------------------
# 1.2. Inspecció individual de cada fitxer
# ------------------------------------------------------------

for genre_idx, genre in enumerate(GENRES):

    genre_files = sorted((DATA_DIR / genre).glob("*.wav"))

    for wav_path in genre_files:

        reasons = []
        warnings = []

        try:
            # Obrim l'àudio sense modificar-lo ni re-mostrejar-lo
            audio, sr = sf.read(wav_path, dtype="float32",
                                always_2d=True)

            # always_2d=True:
            # shape = (nombre de mostres, nombre de canals)

            n_samples, n_channels = audio.shape

            # --------------------------------------------
            # Informació bàsica del fitxer
            # --------------------------------------------

            duration = n_samples / sr if sr > 0 else 0

            # --------------------------------------------
            # Comprovació de longitud
            # --------------------------------------------

            if n_samples == 0:
                reasons.append("Fitxer sense mostres d'àudio")

            elif duration < MIN_DURATION or duration > MAX_DURATION:
                reasons.append(
                    f"Durada anormal: {duration:.2f} s "
                    f"(esperat entre {MIN_DURATION} i {MAX_DURATION} s)"
                )

            # --------------------------------------------
            # Comprovació de freqüència de mostreig
            # --------------------------------------------

            if sr != EXPECTED_SR:
                reasons.append(
                    f"Freqüència de mostreig incorrecta: {sr} Hz"
                )

            # --------------------------------------------
            # Comprovació del nombre de canals
            # --------------------------------------------

            if n_channels != EXPECTED_CHANNELS:
                reasons.append(
                    f"Nombre de canals incorrecte: {n_channels}"
                )

            # --------------------------------------------
            # Comprovació de NaN i Inf
            # --------------------------------------------

            if not np.isfinite(audio).all():
                reasons.append("Presència de NaN o Inf")

            # --------------------------------------------
            # Estadístiques d'amplitud
            # --------------------------------------------

            # Calculem aquestes estadístiques només si el senyal
            # té mostres i tots els valors són finits.

            if n_samples > 0 and np.isfinite(audio).all():

                peak = float(np.max(np.abs(audio)))

                rms = float(np.sqrt(np.mean(audio ** 2)))

                signal_variance = float(np.var(audio))

                # Silenci o senyal pràcticament nul
                if rms < RMS_THRESHOLD:
                    reasons.append(
                        f"Senyal silenciós o pràcticament nul (RMS={rms:.2e})"
                    )

                # Senyal constant o gairebé constant
                if signal_variance < VAR_THRESHOLD:
                    reasons.append(
                        f"Senyal constant o gairebé constant "
                        f"(variància={signal_variance:.2e})"
                    )

                # Aquests valors són sospitosos, però no descarten
                # el fitxer automàticament.
                if peak > 1.0:
                    warnings.append(
                        f"Pic superior a 1.0 (peak={peak:.4f})"
                    )

            else:
                peak = np.nan
                rms = np.nan
                signal_variance = np.nan

            # --------------------------------------------
            # Guardem informació de l'àudio per a l'estudi
            # --------------------------------------------

            stats.append({
                "file": wav_path.name,
                "genre": genre,
                "duration": duration,
                "sr": sr,
                "channels": n_channels,
                "peak": peak,
                "rms": rms,
                "variance": signal_variance
            })

        except Exception as e:
            # Error d'obertura, lectura o decodificació
            reasons.append(f"Error de lectura/decodificació: {e}")

            # Si no s'ha pogut llegir, no disposem de les estadístiques
            duration = np.nan
            sr = np.nan
            n_channels = np.nan
            peak = np.nan
            rms = np.nan
            signal_variance = np.nan

        # ----------------------------------------------------
        # 1.3. Decisió: fitxer vàlid o descartat
        # ----------------------------------------------------

        if reasons:
            discarded_files.append({
                "path": wav_path,
                "genre": genre,
                "genre_idx": genre_idx,
                "reasons": reasons
            })
        else:
            valid_files.append({
                "path": wav_path,
                "genre": genre,
                "genre_idx": genre_idx
            })

        # ----------------------------------------------------
        # 1.4. Avisos (no impliquen descart automàtic)
        # ----------------------------------------------------

        for warning in warnings:
            print(f"[AVÍS] {wav_path.name}: {warning}")


# ============================================================
# 2. RESULTATS DE L'ESTUDI PRELIMINAR
# ============================================================

print("\n" + "=" * 70)
print("[2] DISTRIBUCIÓ DE DURADES")
print("=" * 70)

stats_valid = [
    s for s in stats
    if np.isfinite(s["duration"])
    and any(v["path"].name == s["file"] and v["genre"] == s["genre"]
            for v in valid_files)
]

durations = np.array([s["duration"] for s in stats_valid])

if len(durations) > 0:
    print("\nDurades globals (fitxers vàlids):")
    print(f"  Mínim:                {np.min(durations):.2f} s")
    print(f"  Màxim:                {np.max(durations):.2f} s")
    print(f"  Mitjana:               {np.mean(durations):.2f} s")
    print(f"  Desviació estàndard:   {np.std(durations):.2f} s")

print("\nDurades per gènere:")
for genre in GENRES:
    genre_durations = np.array([
        s["duration"] for s in stats_valid
        if s["genre"] == genre
    ])

    if len(genre_durations) > 0:
        print(
            f"{genre:12s}: "
            f"min={genre_durations.min():.2f}s | "
            f"max={genre_durations.max():.2f}s | "
            f"mean={genre_durations.mean():.2f}s | "
            f"std={genre_durations.std():.2f}s | "
            f"n={len(genre_durations)}"
        )
    else:
        print(f"{genre:12s}: no hi ha fitxers vàlids")


# ============================================================
# 3. FREQÜÈNCIES DE MOSTREIG I CANALS
# ============================================================

print("\n" + "=" * 70)
print("[3] FREQÜÈNCIES DE MOSTREIG I CANALS")
print("=" * 70)

sr_counts = Counter(s["sr"] for s in stats if np.isfinite(s["sr"]))
channel_counts = Counter(
    s["channels"] for s in stats if np.isfinite(s["channels"])
)

print("\nFreqüències de mostreig trobades:")
for sr_value, count in sorted(sr_counts.items()):
    print(f"  {sr_value} Hz: {count} fitxers")

print("\nNombre de canals trobats:")
for channel_value, count in sorted(channel_counts.items()):
    print(f"  {int(channel_value)} canal(s): {count} fitxers")

print(f"\nFreqüència uniforme? {len(sr_counts) == 1}")
print(f"Canals uniformes? {len(channel_counts) == 1}")


# ============================================================
# 4. ESTADÍSTIQUES D'AMPLITUD
# ============================================================

print("\n" + "=" * 70)
print("[4] ESTADÍSTIQUES D'AMPLITUD")
print("=" * 70)

valid_stats = [
    s for s in stats_valid
    if np.isfinite(s["peak"]) and np.isfinite(s["rms"])
]

if valid_stats:
    peaks = np.array([s["peak"] for s in valid_stats])
    rms_values = np.array([s["rms"] for s in valid_stats])

    print(f"\nPeak global:")
    print(f"  Mínim: {peaks.min():.6f}")
    print(f"  Màxim: {peaks.max():.6f}")
    print(f"  Mitjana: {peaks.mean():.6f}")

    print(f"\nRMS global:")
    print(f"  Mínim: {rms_values.min():.6f}")
    print(f"  Màxim: {rms_values.max():.6f}")
    print(f"  Mitjana: {rms_values.mean():.6f}")


# ============================================================
# 5. LLISTAT DE FITXERS DESCARTATS I MOTIUS
# ============================================================

print("\n" + "=" * 70)
print("[5] FITXERS DESCARTATS")
print("=" * 70)

if discarded_files:
    for item in discarded_files:
        print(f"\n{item['path']}")
        for reason in item["reasons"]:
            print(f"  - {reason}")
else:
    print("No s'ha descartat cap fitxer.")


# ============================================================
# 6. RESUM FINAL DE LA NETEJA
# ============================================================

valid_per_genre = Counter(item["genre"] for item in valid_files)
discarded_per_genre = Counter(item["genre"] for item in discarded_files)

print("\n" + "=" * 70)
print("[7] RESUM FINAL")
print("=" * 70)

print(f"Total inicial:    {total_initial}")
print(f"Total descartats: {len(discarded_files)}")
print(f"Total vàlids:    {len(valid_files)}")

print("\nFitxers vàlids per gènere:")
for genre in GENRES:
    print(
        f"{genre:12s}: {valid_per_genre[genre]:3d} vàlids | "
        f"{discarded_per_genre[genre]:3d} descartats"
    )