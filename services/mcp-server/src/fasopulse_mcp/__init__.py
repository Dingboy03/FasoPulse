"""fasopulse_mcp — serveur MCP de FasoPulse (adaptateur mince).

Chaque outil MCP = un appel HTTP à l'API d'inférence ; la réponse est
renvoyée telle quelle, en agrégats, sans aucune donnée par commentaire
ni par auteur. Aucune logique de modèle ici : changer de modèle ne
touche jamais ce service.

Exports sans dépendance au SDK ``mcp`` : ``InferenceClient`` et ses
erreurs (``TimeoutError``, ``AuthError``…). Le serveur (``create_server``
dans ``server.py``) exige le SDK ``mcp`` : il est chargé à la demande,
et la ligne de commande affiche un message clair s'il est absent.
"""
from .client import InferenceClient, InferenceError
from .client import (
    AuthError,
    InvalidRequestError,
    InvalidResponseError,
    PayloadTooLargeError,
    ServerError,
    TimeoutError,
    UnreachableError,
)

__version__ = "0.1.0"

__all__ = [
    "AuthError",
    "InferenceClient",
    "InferenceError",
    "InvalidRequestError",
    "InvalidResponseError",
    "PayloadTooLargeError",
    "ServerError",
    "TimeoutError",
    "UnreachableError",
    "__version__",
]
