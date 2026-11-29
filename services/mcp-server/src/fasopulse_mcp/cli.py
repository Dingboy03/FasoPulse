"""Étape 3 — le point d'entrée : ``python -m fasopulse_mcp`` (transport stdio).

Toute la configuration vient de l'environnement, **rien n'est codé en
dur** (ni URL, ni clé) :

==========  ======================================================
Variable    Rôle
==========  ======================================================
``FASOPULSE_API_URL``   Adresse de l'API d'inférence (obligatoire).
``API_KEY``             Clé d'API (obligatoire).
``FASOPULSE_API_TIMEOUT``  Délai en secondes (optionnel, défaut 60).
==========  ======================================================

Le démarrage est **refusé** (code 2, message explicite) si :

- ``FASOPULSE_API_URL`` est absente ou vide ;
- ``API_KEY`` est absente, vide, ou égale à la valeur factice
  ``changez-moi`` de ``.env.example`` (même règle que l'API
  d'inférence : comparaison à temps constant) ;
- ``FASOPULSE_API_TIMEOUT`` n'est pas un nombre de secondes > 0 ;
- le SDK ``mcp`` n'est pas installé.

Le transport est **stdio** : le protocole MCP passe par stdout, donc
les messages d'exécution vont sur **stderr** et jamais ailleurs.
Codes de sortie : 0 arrêt propre, 2 refus de démarrage.
"""
from __future__ import annotations

import hmac
import os
import sys

from .client import DEFAUT_TIMEOUT, InferenceClient

VAR_URL = "FASOPULSE_API_URL"
VAR_CLE = "API_KEY"
VAR_TIMEOUT = "FASOPULSE_API_TIMEOUT"

# Selon .env.example (fichier lisible, valeur factice) : il ne s'agit pas
# d'un secret, mais d'une valeur à refuser au démarrage « changez-moi ».
VALEUR_EXEMPLE_CLE = "changez-moi"


def lire_environnement(environ: dict[str, str] | None = None) -> tuple[str, str, float]:
    """Lit les trois variables et les valide ; renvoie ``(url, clé, délai)``.

    Lève ``RuntimeError`` avec un message prêt à afficher. Le message ne
    reprend jamais la valeur de la clé lue.
    """
    accueil = os.environ if environ is None else environ

    url = (accueil.get(VAR_URL) or "").strip()
    if not url:
        raise RuntimeError(
            f"{VAR_URL} absente ou vide : indiquez l'adresse de l'API d'inférence "
            "(par exemple sur 127.0.0.1:8000)."
        )

    cle = (accueil.get(VAR_CLE) or "").strip()
    if not cle:
        raise RuntimeError(
            f"{VAR_CLE} absente ou vide : le serveur MCP refuse de démarrer. "
            "Définissez une clé forte (ne copiez pas la valeur factice de .env.example)."
        )
    if hmac.compare_digest(cle.encode("utf-8"), VALEUR_EXEMPLE_CLE.encode("utf-8")):
        raise RuntimeError(
            f"{VAR_CLE} vaut la valeur factice de .env.example : le serveur MCP refuse de "
            "démarrer. Définissez une clé forte."
        )

    brut = (accueil.get(VAR_TIMEOUT) or "").strip()
    if brut:
        try:
            delai = float(brut)
        except ValueError as exc:
            raise RuntimeError(
                f"{VAR_TIMEOUT} doit être un nombre de secondes (reçu : « {brut} »)."
            ) from exc
        if delai <= 0:
            raise RuntimeError(f"{VAR_TIMEOUT} doit être strictement positif (reçu : « {brut} »).")
    else:
        delai = DEFAUT_TIMEOUT
    return url, cle, delai


def construire_client(environ: dict[str, str] | None = None) -> InferenceClient:
    """Lit l'environnement et construit le client (exposition de test, sans démarrer)."""
    url, cle, delai = lire_environnement(environ)
    return InferenceClient(url, cle, timeout=delai)


def main(argv: list[str] | None = None) -> int:
    """Valide l'environnement puis lance le serveur en transport stdio.

    Sans option : tout vient de l'environnement (documenté en en-tête).
    La validation précède l'import du SDK ``mcp`` : une clé déficiente
    refuse le démarrage même sans SDK installé.
    """
    del argv  # pas d'option en ligne de commande : l'environnement suffit

    try:
        client = construire_client()
    except RuntimeError as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 2

    try:
        from .server import create_server  # import tardif (pas de SDK si refus de démarrer)

        serveur = create_server(client)
    except ImportError:
        print(
            "erreur : le SDK « mcp » n'est pas installé ; installez le service avec "
            "« pip install -e services/mcp-server » depuis la racine du dépôt",
            file=sys.stderr,
        )
        return 2

    # Transport stdio (défaut du SDK) : rien à écrire sur stdout, le
    # protocole MCP l'occupe ; une seule ligne de vie sur stderr, sans
    # clé ni URL (l'adresse n'est pas secrète mais rien ne la réclame).
    print("serveur MCP « fasopulse » en attente sur stdio (trois outils ; "
          "résultats agrégés uniquement)", file=sys.stderr)
    serveur.run()
    print("arrêt du serveur MCP", file=sys.stderr)
    return 0
