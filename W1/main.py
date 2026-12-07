"""Setmana 1: estudi preliminar del dataset + experiment BoAW (k=10, RF de 200 arbres).

Tota la lògica viu a boaw_pipeline.py. La neteja (inclòs el fitxer corrupte
jazz.00054.wav) es fa automàticament dins de extract_features().

Ús (des de l'arrel del repositori):
    python W1/main.py
"""
from boaw_pipeline import DEFAULT_DATA_DIR, run_experiment, run_preliminary_study


def main():
    run_preliminary_study(DEFAULT_DATA_DIR)  # informes de neteja
    run_experiment()                          # k=10, partició 80/20, RF(200)


if __name__ == "__main__":
    main()
