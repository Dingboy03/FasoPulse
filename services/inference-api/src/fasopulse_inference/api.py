"""Étape 3 — l'API HTTP (FastAPI) : routes, clé d'API et limites.

Routes (README §5) :

| Route | Accès | Rôle |
|---|---|---|
| ``GET /v1/health`` | sans clé | ``{"status": "ok"}`` |
| ``GET /v1/model``  | clé    | ``run_id``, ``version``, ``labels`` |
| ``POST /v1/analyze`` | clé  | corps → réponse agrégée de ``analyze()`` |

Sécurité et confidentialité :

- clé d'API dans la variable d'environnement ``API_KEY``, comparée avec
  ``hmac.compare_digest`` (comparaison à temps constant) ; **refus de
  démarrer** si la clé est absente, vide, ou égale à la valeur factice de
  ``.env.example`` (lisible, ce n'est pas un secret : c'est la valeur
  « changez-moi ») ;
- limites : ≤ 2 000 commentaires et ≤ 5 000 caractères par commentaire
  (HTTP 413, charge trop grande), titre ≤ 500 caractères (HTTP 422) ;
- **aucune** route ne renvoie de prédiction par commentaire et **aucune
  journalisation** des textes reçus : les messages d'erreur ci-dessous ne
  reprennent ni titre ni commentaire ;
- **prédicteur incohérent** (position « sur le sujet » sans aucune masse de
  probabilité sur le sujet) : HTTP 422, détail générique « prédicteur
  incohérent », aucun pourcentage inventé ;
- l'API n'écoute que ``127.0.0.1`` par défaut (voir ``cli.py``).
"""
from __future__ import annotations

import hmac
import os

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel

from fasopulse_common import EmptyDistributionError, POSITIONS, SchemaError, ThreadError

from . import __version__
from .predictor import Predictor
from .service import EmptyAnalysisError, analyze

# Selon .env.example (fichier lisible, valeurs factices) : il ne s'agit pas
# d'un secret, mais d'une valeur à refuser au démarrage.
VALEUR_EXEMPLE_CLE = "changez-moi"

EN_TETE_CLE = "X-API-Key"
MAX_COMMENTAIRES = 2_000          # limite de taille de charge → 413
MAX_CAR_COMMENTAIRE = 5_000       # limite de taille de charge → 413
MAX_CAR_TITRE = 500               # limite de validation de champ → 422

SEUIL_BASSE_CONFIANCE = 0.5  # renvoyé dans ``confidence.low_confidence_share`` (service)
CODE_NON_AUTORISE = 401


def _lire_cle_environnement() -> str:
    """Lit ``API_KEY`` ; refuse de démarrer si absente, vide ou factice.

    Le message ne reprend jamais la valeur lue.
    """
    cle = (os.environ.get("API_KEY") or "").strip()
    if not cle:
        raise RuntimeError(
            "API_KEY absente ou vide : l'API refuse de démarrer. "
            "Définissez une clé forte (ne copiez pas la valeur factice de .env.example)."
        )
    if hmac.compare_digest(cle.encode("utf-8"), VALEUR_EXEMPLE_CLE.encode("utf-8")):
        raise RuntimeError(
            "API_KEY vaut la valeur factice de .env.example : l'API refuse de démarrer. "
            "Définissez une clé forte."
        )
    return cle


def _verifier_cle(request: Request) -> None:
    """Dépendance FastAPI : en-tête ``X-API-Key`` obligatoire et correct (401 sinon)."""
    cle = request.app.state.api_key
    fournie = request.headers.get(EN_TETE_CLE)
    if fournie is None or not hmac.compare_digest(
        fournie.encode("utf-8"), str(cle).encode("utf-8")
    ):
        raise HTTPException(
            status_code=CODE_NON_AUTORISE,
            detail="clé d'API absente ou invalide",  # « absente ou » : ne rien révéler
        )


class CommentaireRecu(BaseModel):
    """Un commentaire de la requête ``/v1/analyze``."""

    text: str
    id: str | None = None
    parent_id: str | None = None


class AnalyseRecue(BaseModel):
    """Corps de la requête ``/v1/analyze`` (les champs inconnus sont ignorés)."""

    title: str
    text: str | None = None
    comments: list[CommentaireRecu]


def create_app(predictor: Predictor, api_key: str | None = None) -> FastAPI:
    """Construit l'application FastAPI autour d'un prédicteur.

    ``api_key`` permet de tester sans variable d'environnement ; à ``None``,
    la clé vient de ``API_KEY`` (refus de démarrer si absente ou factice).
    """
    if api_key is None:
        api_key = _lire_cle_environnement()
    app = FastAPI(
        title="FasoPulse — API d'inférence",
        version=__version__,
        # Documentation interactive désactivée : aucune surface publique inutile.
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.predictor = predictor
    app.state.api_key = str(api_key)

    @app.get("/v1/health")
    def sante() -> dict:
        """« Sonde de vie », sans clé (aucune donnée exposée)."""
        return {"status": "ok"}

    @app.get("/v1/model", dependencies=[Depends(_verifier_cle)])
    def modele(request: Request) -> dict:
        """Identité du modèle servi (aucun texte, aucune prédiction)."""
        servi = request.app.state.predictor
        labels = getattr(servi, "labels", None) or tuple(p.value for p in POSITIONS)
        return {"run_id": servi.run_id, "version": servi.version, "labels": list(labels)}

    @app.post("/v1/analyze", dependencies=[Depends(_verifier_cle)])
    def analyser(requête: AnalyseRecue, request: Request) -> dict:
        """Analyse agrégée d'un post ; la réponse est au contrat du README §4."""
        # Limites de taille (aucun texte repris dans les messages).
        if len(requête.comments) > MAX_COMMENTAIRES:
            raise HTTPException(
                status_code=413,
                detail=f"trop de commentaires (limite : {MAX_COMMENTAIRES})",
            )
        if any(len(c.text) > MAX_CAR_COMMENTAIRE for c in requête.comments):
            raise HTTPException(
                status_code=413,
                detail=f"commentaire trop long (limite : {MAX_CAR_COMMENTAIRE} caractères)",
            )
        if len(requête.title) > MAX_CAR_TITRE:
            raise HTTPException(
                status_code=422,
                detail=f"titre trop long (limite : {MAX_CAR_TITRE} caractères)",
            )
        predicteur = request.app.state.predictor
        brut = [
            {"text": c.text, "id": c.id, "parent_id": c.parent_id} for c in requête.comments
        ]
        try:
            return analyze(predicteur, requête.title, brut, text=requête.text)
        except EmptyAnalysisError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except EmptyDistributionError as exc:
            # Le prédicteur annonce une position « sur le sujet » sans aucune
            # masse de probabilité sur le sujet : le défaut vient de la
            # prédiction, pas de la requête. Message générique (aucun texte
            # reçu, aucun pourcentage inventé).
            raise HTTPException(
                status_code=422,
                detail="prédicteur incohérent : pourcentages sur le sujet indisponibles",
            ) from exc
        except (ThreadError, SchemaError, ValueError) as exc:
            # Messages du service : ids/noms de champs, jamais de texte.
            raise HTTPException(status_code=422, detail=f"requête rejetée : {exc}") from exc

    return app
