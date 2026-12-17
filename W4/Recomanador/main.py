"""Punt d'entrada de la línia d'ordres del recomanador W4."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import recomanador as R


def main(argv=None):
    return R.main(argv)


if __name__ == "__main__":
    main()
