"""Tests du collecteur (HTML 100 % synthétique, aucun contenu réel de lefaso.net).

Depuis la racine du dépôt :
    python -m unittest discover -s services/collector/tests -t services/collector
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _p in (_ROOT / "services" / "collector" / "src", _ROOT / "libs" / "common" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
