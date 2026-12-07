from boaw_pipeline import (
    DEFAULT_CACHE_PATH,
    DEFAULT_DATA_DIR,
    K_CLUSTERS,
    N_MFCC,
    SEED,
    run_experiment,
)


def main():
    run_experiment(
        data_dir=DEFAULT_DATA_DIR,
        cache_path=DEFAULT_CACHE_PATH,
        n_mfcc=N_MFCC,
        k=K_CLUSTERS,
        seed=SEED,
        force_recompute=True,  # Canvia a True si modifiques les features a extreure
    )


if __name__ == "__main__":
    main()
