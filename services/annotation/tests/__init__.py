"""Tests de l'outil d'annotation (données inventées).

Depuis la racine du dépôt :
    python -m unittest discover -s services/annotation/tests -t services/annotation
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _p in (_ROOT / "services" / "annotation" / "src", _ROOT / "libs" / "common" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
