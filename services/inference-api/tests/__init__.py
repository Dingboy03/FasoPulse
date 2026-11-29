"""Tests de l'API d'inférence (données 100 % inventées).

Depuis la racine du dépôt :

    python -m unittest discover -s services/inference-api/tests -t services/inference-api

Prédicteur ``FakePredictor`` : aucun modèle, aucun réseau, aucune donnée
réelle. Les textes « commentaires » ci-dessous sont des phrases inventées,
ainsi que les titres d'articles. Aucune adresse e-mail (les fixtures n'en
contiennent pas et aucune n'est construite : pas nécessaire ici).
"""
import sys
from pathlib import Path

_RACINE = Path(__file__).resolve().parents[3]
for _chemin in (_RACINE / "services" / "inference-api" / "src", _RACINE / "libs" / "common" / "src"):
    if str(_chemin) not in sys.path:
        sys.path.insert(0, str(_chemin))
