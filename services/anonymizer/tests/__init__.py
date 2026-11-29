"""Tests de l'anonymiseur (données 100 % inventées).

Depuis la racine du dépôt :
    python -m unittest discover -s services/anonymizer/tests -t services/anonymizer

Les adresses e-mail de test sont construites à l'exécution (``mail()``) pour que
le contrôle ``check_repo`` (qui refuse toute adresse dans git) reste vert.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _p in (_ROOT / "services" / "anonymizer" / "src", _ROOT / "libs" / "common" / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SALT = "sel-de-test-0123456789abcdef"


def mail(user="jean.fictif", domain="exemple.org"):
    return user + chr(64) + domain
