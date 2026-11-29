"""Étape 4 — la ligne de commande : ``python -m fasopulse_inference serve``.

    python -m fasopulse_inference serve --model fake --port 8000
    python -m fasopulse_inference serve --model models/<run_id> --host 127.0.0.1

``--model`` omis ou ``fake`` : ``FakePredictor`` (aucun import de torch ni
d'aucune dépendance du modèle). Un chemin de dossier : ``HFPredictor``
(torch/transformers requis, extra ``[model]``).

La clé d'API doit être définie dans ``API_KEY`` : l'API refuse de démarrer
sinon (message explicite, voir ``api.py``). Codes de sortie : 0 succès,
2 erreur d'argument ou de démarrage.
"""
from __future__ import annotations

import argparse
import sys

from .predictor import load_predictor


def main(argv: list[str] | None = None) -> int:
    """Commande ``serve`` ; renvoie un code de sortie."""
    parser = argparse.ArgumentParser(
        prog="fasopulse-inference",
        description="FasoPulse — API d'inférence : opinion d'un post en pourcentages agrégés",
    )
    sous_commandes = parser.add_subparsers(dest="commande", required=True)
    serve = sous_commandes.add_parser("serve", help="démarre l'API HTTP (127.0.0.1 par défaut)")
    serve.add_argument(
        "--model",
        default=None,
        metavar="CHEMIN|fake",
        help="dossier du modèle (models/<run_id>) ; « fake » ou omis → FakePredictor (sans torch)",
    )
    serve.add_argument("--host", default="127.0.0.1", help="interface d'écoute (défaut 127.0.0.1)")
    serve.add_argument("--port", type=int, default=8000, help="port d'écoute (défaut 8000)")
    args = parser.parse_args(argv)

    try:
        predictor = load_predictor(args.model)
    except (ImportError, FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 2

    # Import tardif : « serve --help » fonctionne sans avoir importé fastapi.
    from .api import create_app  # noqa: PLC0415 — import local volontaire

    try:
        application = create_app(predictor)
    except RuntimeError as exc:  # clé d'API déficiente : refus de démarrer
        print(f"erreur : {exc}", file=sys.stderr)
        return 2

    import uvicorn  # noqa: PLC0415 — import local volontaire

    uvicorn.run(application, host=args.host, port=args.port)
    print("arrêt de l'API")
    return 0
