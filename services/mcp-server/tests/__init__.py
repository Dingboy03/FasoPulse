"""Tests du serveur MCP (données 100 % inventées).

Depuis la racine du dépôt :
    python -m unittest discover -s services/mcp-server/tests -t services/mcp-server

Aucun test n'ouvre un fichier de ``data/`` et aucune adresse n'est
formée : titres, arts et commentaires sont des phrases d'essai. Les
tests de câblage du serveur sautent avec un motif explicite si le SDK
``mcp`` n'est pas installé (voir ``test_server``).
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[3]
for _p in (_ROOT / "services" / "mcp-server" / "src",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# -- Fixtures communes (toutes inventées, conformes au contrat § 4) -----

URL_INF = "http://api-inference.essai.test"
CLE_TEST = "cle-de-test-explicite-0123456789abcdef"
TITRE = "Article d'essai sur l'opinion en ligne"
TEXTE_ARTICLE = "Corps de texte d'essai, inventé pour les tests."
COMMENTAIRES = [
    "Premier commentaire d'essai, favorable.",
    "Deuxième commentaire d'essai, défavorable.",
    "Troisième commentaire d'essai, plutôt neutre.",
]

# Réponse simulée de POST /v1/analyze (contrat § 4 de services/inference-api) :
# uniquement des agrégats, aucun champ par commentaire ni par auteur.
REPONSE = {
    "total": 120,
    "counts": {"favorable": 40, "defavorable": 55, "neutre": 15, "hors_sujet": 10},
    "percentages": {"favorable": 33.3, "defavorable": 45.8, "neutre": 12.5, "hors_sujet": 8.4},
    "percentages_on_topic": {"favorable": 36.4, "defavorable": 50.0, "neutre": 13.6},
    "ironie_rate": 0.08,
    "toxique_rate": 0.05,
    "confidence": {"mean_max_prob": 0.81, "low_confidence_share": 0.12},
    "model": {"run_id": "run-essai-20261030", "version": "v1"},
    "warnings": [],
}

# Formule figée du résumé (arrondis au plus proche ; 12,5 → 12, arrondi
# d'ingénieur Python) : à changer avec le test, jamais sans lui.
RESUME_ATTENDU = (
    "Sur 120 commentaires : 46 % défavorables, 33 % favorables, "
    "12 % neutres, 8 % hors-sujet; 8 % d'ironie, 5 % de toxicité."
)
