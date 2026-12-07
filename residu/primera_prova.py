from pathlib import Path
import os
os.environ["LOKY_MAX_CPU_COUNT"] = "8"  # posa el nombre de nuclis de la teva màquina
import librosa
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler



# --- Extracció de característiques i partició (80% Train / 20% Test) ---

DATA_DIR = Path("data/genres_original")
GENRES = sorted([p.name for p in DATA_DIR.iterdir() if p.is_dir()])

X_tracks = []  # Llista de matrius: cada element té forma (n_frames, n_mfcc)
y_tracks = []  # Etiqueta numèrica del gènere (0 a 9)

print("1. Carregant àudios i extraient MFCCs...")
for genre_idx, genre in enumerate(GENRES):
    for wav_path in sorted((DATA_DIR / genre).glob("*.wav")):
        # Saltem l'arxiu corrupte conegut de GTZAN
        if wav_path.name == "jazz.00054.wav":
            continue

        # Carreguem l'àudio a 22.050 Hz i extraiem 20 MFCCs per finestra temporal
        y_audio, sr = librosa.load(wav_path, sr=22050, duration=30.0)
        mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=20)

        # Transposem perquè les files siguin els instants de temps (frames) i les columnes les features
        X_tracks.append(mfcc.T)
        y_tracks.append(genre_idx)

y_tracks = np.array(y_tracks)

# Partició estratificada 80% Train / 20% Test (manté la proporció dels 10 gèneres)
X_train_tracks, X_test_tracks, y_train, y_test = train_test_split(
    X_tracks, y_tracks, test_size=0.20, random_state=42, stratify=y_tracks
)



# --- Creació del diccionari acústic amb K-Means (k = 10) ---

print("2. Entrenant K-Means (k=10) sobre els frames de Train...")
# Apilem tots els frames de les cançons d'entrenament: forma (~1.030.000, 20)
train_frames = np.vstack(X_train_tracks)

# Estandarditzem les característiques (mitjana 0, desviació 1)
scaler = StandardScaler()
train_frames_scaled = scaler.fit_transform(train_frames)

# Utilitzem MiniBatchKMeans (mateix resultat que KMeans però molt més ràpid amb >1M de vectors)
k = 10
kmeans = MiniBatchKMeans(n_clusters=k, random_state=42, batch_size=4096)
kmeans.fit(train_frames_scaled)



# --- Construcció del Bag of Audio Words (BoAW) i classificació ---

def compute_boaw(tracks_list, scaler_model, kmeans_model, n_clusters):
    boaw_features = []
    for track_frames in tracks_list:
        # Escalar els frames de la cançó i assignar cada frame al clúster més proper
        scaled = scaler_model.transform(track_frames)
        words = kmeans_model.predict(scaled)

        # Comptar freqüències de cada clúster (0 a k-1) i normalitzar (histograma de densitat)
        hist, _ = np.histogram(words, bins=np.arange(n_clusters + 1), density=True)
        boaw_features.append(hist)
    return np.array(boaw_features)


print("3. Construint histogrames Bag of Audio Words...")
X_train_boaw = compute_boaw(X_train_tracks, scaler, kmeans, k)
X_test_boaw = compute_boaw(X_test_tracks, scaler, kmeans, k)

# Entrenem un classificador supervisat sobre els histogrames de 10 dimensions
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train_boaw, y_train)

# Avaluació al conjunt de Test
y_pred = clf.predict(X_test_boaw)
print(f"\nAccuracy al Test (20%): {accuracy_score(y_test, y_pred):.2%}\n")
print(classification_report(y_test, y_pred, target_names=GENRES))