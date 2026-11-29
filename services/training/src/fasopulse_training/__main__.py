"""Point d'entrée : ``python -m fasopulse_training …`` (voir ``cli.py``)."""
import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
