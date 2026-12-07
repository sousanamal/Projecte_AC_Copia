from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from boaw_pipeline import build_boaw, create_dictionary, extract_features


def main():
    # Configuració de rutes i paràmetres
    base_dir = Path(__file__).resolve().parent
    data_dir = base_dir / "data" / "genres_original"
    cache_path = base_dir / "cache" / "gtzan_mfcc.pkl"
    k_clusters = 10
    seed = 42

    # 1. Extracció (o càrrega des de disc) de característiques numèriques
    X_tracks, y_tracks, genres = extract_features(
        data_dir=data_dir,
        cache_path=cache_path,
        n_mfcc=20,
        force_recompute=False,  # Canvia a True si modifiques les features a extreure
    )

    # Partició aleatòria estratificada: 80% Train / 20% Test
    X_train_tracks, X_test_tracks, y_train, y_test = train_test_split(
        X_tracks, y_tracks, test_size=0.20, random_state=seed, stratify=y_tracks
    )

    # 2. Creació del diccionari acústic (només amb Train)
    scaler, kmeans = create_dictionary(X_train_tracks, k=k_clusters, random_state=seed)

    # 3. Construcció del Bag of Audio Words (Train i Test)
    X_train_boaw, X_test_boaw = build_boaw(
        X_train_tracks, X_test_tracks, scaler, kmeans
    )

    # Entrenament i avaluació del model classificatori
    print("\nEntrenant classificador Random Forest...")
    clf = RandomForestClassifier(n_estimators=200, random_state=seed)
    clf.fit(X_train_boaw, y_train)

    y_pred = clf.predict(X_test_boaw)
    print(f"\nAccuracy al Test (20%): {accuracy_score(y_test, y_pred):.2%}\n")
    print(classification_report(y_test, y_pred, target_names=genres))


if __name__ == "__main__":
    main()