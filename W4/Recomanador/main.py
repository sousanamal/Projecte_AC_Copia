"""Punt d'entrada del recomanador musical (W4). Tots els paràmetres es canvien al bloc de configuració de recomanador.py.

Ordre normal d'ús (des de l'arrel del repositori):
    python W4/Recomanador/main.py prepare                       # vocabulari + classificador + catàleg (només train)
    python W4/Recomanador/main.py validate                      # ajusta T, ALPHA... a VALIDATION -> results/config_final.json
    python W4/Recomanador/main.py recommend ruta/a/canco.wav    # recomana 5 cançons
    python W4/Recomanador/main.py recommend --test-index 0      # recomana per a la 1a cançó de la partició de test
    python W4/Recomanador/main.py evaluate                      # avaluació final sobre TEST (fer-ho un cop, al final)
    python W4/Recomanador/main.py info                          # mostra la configuració i l'estat dels artefactes
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recomanador as R          # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="entrena vocabulari, classificador i catàleg (només train)")
    p.add_argument("--force", action="store_true", help="refà els artefactes encara que existeixin")
    sub.add_parser("validate", help="ajusta T/ALPHA/distància a validation")
    p = sub.add_parser("recommend", help="recomana a partir d'un àudio o d'una cançó de test")
    p.add_argument("audio", nargs="?", help="ruta a un fitxer d'àudio (.wav)")
    p.add_argument("--test-index", type=int, help="posició dins la partició de test (alternativa a l'àudio)")
    p.add_argument("-k", type=int, help="nombre de recomanacions (per defecte N_RECOMMENDATIONS)")
    p.add_argument("--json", action="store_true", help="sortida en JSON")
    sub.add_parser("evaluate", help="avaluació final sobre test")
    sub.add_parser("info", help="configuració i artefactes")
    a = ap.parse_args(argv)

    cfg = R.validate_config(R.current_config())
    if a.cmd == "prepare":
        R.prepare(cfg, force=a.force)
    elif a.cmd == "info":
        print(json.dumps({k: str(v) if isinstance(v, Path) else v for k, v in cfg.items()}, indent=2, default=str))
        files, y, genres, split = R.get_dataset(cfg)
        vfp = R.vocab_fingerprint(cfg, [files[i] for i in split["train"]])
        print("empremta vocabulari:", vfp, "· empremta classificador:", R.classifier_fingerprint(cfg, vfp))
        print("artefactes existents:", R.artifact_dir(cfg, vfp).exists())
        print({k: len(v) for k, v in split.items()})
    elif a.cmd == "validate":
        import avaluacio
        rec = R.Recommender(cfg, use_tuned=False)
        avaluacio.validate(rec)
    elif a.cmd == "evaluate":
        import avaluacio
        rec = R.Recommender(cfg)
        avaluacio.evaluate_test(rec)
    elif a.cmd == "recommend":
        rec = R.Recommender(cfg)
        over = {"k": a.k} if a.k else {}
        if rec.cfg["SECOND_GENRE_THRESHOLD"] is None:
            sys.exit("SECOND_GENRE_THRESHOLD és pendent: executeu primer 'validate' (o fixeu-lo a recomanador.py).")
        if a.test_index is not None:
            import avaluacio
            Q = avaluacio.QuerySet(rec, "test")
            i = a.test_index
            res = rec.recommend_vector(Q.H[i], name=Q.files[i], exclude_files={Path(Q.files[i]).name}, **over)
        elif a.audio:
            try:
                res = rec.recommend_audio(a.audio, **over)
            except (ValueError, FileNotFoundError) as e:          # àudio corrupte, buit, inexistent o amb 'img'
                sys.exit(f"ERROR: {e}")
        else:
            sys.exit("Indiqueu un fitxer d'àudio o --test-index N")
        print(json.dumps(res, indent=2, ensure_ascii=False) if a.json else R.format_result(res))


if __name__ == "__main__":
    main()
