"""Tests de l'évaluateur (données 100 % inventées).

Depuis la racine du dépôt :
    python -m unittest discover -s services/evaluation/tests -t services/evaluation

Aucun texte de commentaire réel, aucune adresse e-mail littérale (``check_repo``
refuse celles présentes dans git). Les sorties des tests sont écrites dans des
dossiers temporaires, jamais sous ``data/``.

Les chemins des services voisins (training, inference-api) sont ajoutés ici :
leur code est utilisé par :mod:`fasopulse_evaluation.run` et ``baselines``.
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _p in (
    _ROOT / "services" / "evaluation" / "src",
    _ROOT / "services" / "training" / "src",
    _ROOT / "services" / "inference-api" / "src",
    _ROOT / "libs" / "common" / "src",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
