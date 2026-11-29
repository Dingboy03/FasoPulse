"""Tests de fasopulse_common (données 100 % synthétiques, aucune donnée réelle).

Lancement sans installation, depuis la racine du dépôt :
    python -m unittest discover -s libs/common/tests -t libs/common
"""
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
