"""
Primera prova: estudi preliminar del dataset + experiment BoAW (k=10).

Tota la lògica viu a boaw_pipeline.py. La neteja (inclòs el fitxer corrupte
de jazz) es fa automàticament dins de extract_features(), per això aquí
no hi ha cap exclusió manual de fitxers.
"""

from boaw_pipeline import DEFAULT_DATA_DIR, run_experiment, run_preliminary_study


def main():
    # Estudi preliminar: informes de neteja del dataset
    run_preliminary_study(DEFAULT_DATA_DIR)

    # Experiment complet amb els paràmetres per defecte (k=10, RF de 200 arbres)
    run_experiment()


if __name__ == "__main__":
    main()