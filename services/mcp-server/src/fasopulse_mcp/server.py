"""Étape 2 — le serveur MCP (``FastMCP``) et ses trois outils.

- Chaque outil se borne à un appel HTTP au client (``client.py``) et la
réponse est renvoyée telle quelle (éventuellement résumée en une
phrase). Seul ajout : ``summary``, une phrase d'agrégats pour
``analyze_comments`` (formule figée ci-dessous, testée comme une
spécification).

Confidentialité :

- résultats **agrégés uniquement** : aucune analyse par commentaire ni
  par auteur n'est exposée (les outils n'en produisent pas, l'API
  amont non plus) ;
- descriptions d'outils en français avec la mention exigée ;
- **aucun journal** : rien n'est tracé côté serveur (le SDK écrit
  éventuellement sur stderr sur sa propre initiative, hors texte de
  commentaires) ;
- aucune collecte web : il n'y a pas d'outil de collecte de page
  (le périmètre appartient à ``services/collector``).

Le SDK ``mcp`` n'est importé **que** dans ``create_server`` : le reste
du paquet (client, résumé, ligne de commande) fonctionne sans lui.
"""
from __future__ import annotations

import math

from .client import InferenceClient

# Champ ajouté à la réponse de /v1/analyze pour l'outil analyze_comments.
CLE_RESUME = "summary"


def _pourcent(valeur: object) -> int | None:
    """Convertit un pourcentage (nombre) en entier arrondi, sinon ``None``."""
    if isinstance(valeur, (int, float)) and math.isfinite(float(valeur)):
        return int(round(float(valeur)))
    return None


def resume(reponse: object) -> str:
    """Une phrase d'agrégats, formule figée (chaque chiffre vient de la réponse).

    Chiffres retenus : ``total`` s'il est présent, sinon la somme de
    ``counts`` ; les pourcentages des quatre positions ; les taux
    d'ironie et de toxicité s'ils ne valent pas ``null``. La confiance
    (``mean_max_prob`` et autres détails) reste dans la dict renvoyée
    au client MCP, non répétée dans la phrase.

    Si la réponse n'apporte aucun agrégat exploitable, la phrase le dit
    sans rien inventer : aucun chiffre n'est fabriqué.

    La fonction ne voit **que** la réponse (agrégats) : elle ne peut pas
    dévoiler de texte de commentaire, et le test le prouve.
    """
    if not isinstance(reponse, dict):
        return "Réponse inattendue de l'API d'inférence : aucun agrégat exploitable."

    pourcentages = reponse.get("percentages") or {}
    counts = reponse.get("counts") or {}
    total = reponse.get("total")
    if not isinstance(total, int) or isinstance(total, bool):
        # Le contrat garantit « total » ; sinon, somme des counts (arithmétique d'agrégats).
        # Une réponse malformée ne doit jamais faire crasher l'outil.
        try:
            total = sum(int(c) for c in counts.values()) if counts else None
        except (TypeError, ValueError):
            total = None

    positions = (
        ("defavorable", "défavorables"),
        ("favorable", "favorables"),
        ("neutre", "neutres"),
        ("hors_sujet", "hors-sujet"),
    )
    chiffres: list[str] = []
    for cle, libelle in positions:
        valeur = _pourcent(pourcentages.get(cle))
        if valeur is not None:
            chiffres.append(f"{valeur} % {libelle}")

    if not chiffres:
        return "Réponse de l'API d'inférence sans agrégat exploitable : aucun chiffre n'est inventé."

    phrase = "Nombre de commentaires inconnu" if total is None else f"Sur {total} commentaires"
    sortie = [f"{phrase} : " + ", ".join(chiffres)]

    # Les taux (si le modèle les prédit) forment un seul groupe, séparé
    # du reste de la phrase par « ; ».
    taux_groupe = []
    for cle, libelle in (("ironie_rate", "d'ironie"), ("toxique_rate", "de toxicité")):
        taux = reponse.get(cle)
        valeur = _pourcent(float(taux) * 100 if isinstance(taux, (int, float))
                           and math.isfinite(float(taux)) else None)
        if valeur is not None:
            taux_groupe.append(f"{valeur} % {libelle}")
    if taux_groupe:
        sortie.append(", ".join(taux_groupe))

    return "; ".join(sortie) + "."


def reponse_avec_resume(reponse: object) -> dict:
    """Renvoie la réponse telle quelle, avec le champ ``summary`` ajouté.

    Une copie (superficielle) est créée : la dict d'entrée n'est pas
    modifiée, les sous-objets (``percentages``…) sont partagés et
    restent inchangés.
    """
    if not isinstance(reponse, dict):
        raise TypeError("reponse doit être un dict (réponse du contrat § 4 de l'API d'inférence)")
    return {**reponse, CLE_RESUME: resume(reponse)}


def create_server(client: InferenceClient) -> object:
    """Construit le serveur ``FastMCP("fasopulse")`` au-dessus du client.

    Oblige le SDK ``mcp`` (charge à la demande : l'absence de ce SDK ne
    doit pas empêcher d'importer le paquet). Un seul transport est
    exposé par la ligne de commande : **stdio**.
    """
    if not isinstance(client, InferenceClient):  # garde-fou : rien de « par défaut »
        raise TypeError("client obligatoire : passez un InferenceClient (aucun substitut intégré)")

    from mcp.server.fastmcp import FastMCP  # import tardif : dépendance du serveur uniquement

    mcp = FastMCP("fasopulse")

    @mcp.tool()
    def analyze_comments(
        title: str,
        comments: list[str],
        article_text: str | None = None,
    ) -> dict:
        """Analyse l'opinion d'un article et de ses commentaires : pourcentages par position (favorable, défavorable, neutre, hors-sujet), taux d'ironie et de toxicité, confiance. Résultat agrégé uniquement, aucune analyse par commentaire ni par auteur. Les commentaires sont fournis en paramètre (aucune collecte de page ici)."""
        reponse = client.analyze(title=title, comments=list(comments), text=article_text)
        return reponse_avec_resume(reponse)

    @mcp.tool()
    def model_info() -> dict:
        """Identité du modèle d'analyse servi : run_id, version et labels. Résultat agrégé uniquement, aucune analyse par commentaire ni par auteur."""
        return client.model()

    @mcp.tool()
    def health() -> dict:
        """Sonde de vie de l'API d'inférence (sans clé d'API dans la requête). Résultat agrégé uniquement, aucune analyse par commentaire ni par auteur."""
        return client.health()

    return mcp
