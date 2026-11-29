"""Tests du service training (données 100 % inventées).

Depuis la racine du dépôt :
    python -m unittest discover -s services/training/tests -t services/training

T1 ne doit jamais importer torch ni transformers. Aucune adresse e-mail
littérale n'est écrite ici (``check_repo`` refuse celles présentes dans git).
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _p in (_ROOT / "services" / "training" / "src", _ROOT / "libs" / "common" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
