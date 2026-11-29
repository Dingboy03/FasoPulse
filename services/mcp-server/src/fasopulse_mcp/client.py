"""Étape 1 — le client HTTP de l'API d'inférence (tête de pont de l'adaptateur).

Chaque méthode = un appel HTTP suivi de la traduction du résultat en
objet Python ; la réponse est renvoyée **telle quelle** (aucune logique
de modèle ici). Contrat amont : ``services/inference-api/README.md``
§ 4 (réponse ``/v1/analyze``) et § 5 (routes).

Confidentialité :

- la clé d'API ne circule que dans l'en-tête ``X-API-Key`` : elle
  n'apparaît dans aucune URL et dans **aucun message d'erreur** ;
- les messages d'erreur ne reprennent ni le corps de la réponse ni le
  texte des commentaires : ils ne citent que le code HTTP et une cause
  générique (le corps d'un 4xx peut contenir des échos de la requête,
  donc on ne le lit jamais) ;
- le client n'écrit **aucun journal** : rien n'est tracé, donc ni texte
  de commentaire ni clé ne peuvent sortir.
"""
from __future__ import annotations

import httpx

EN_TETE_CLE = "X-API-Key"      # nom d'en-tête imposé par le contrat amont (§ 5)
DEFAUT_TIMEOUT = 60.0          # secondes, surchargeable à la construction


class InferenceError(Exception):
    """Erreur prévue du dialogue avec l'API d'inférence (message lisible, sans donnée personnelle)."""


class AuthError(InferenceError):
    """HTTP 401/403 : clé d'API absente ou invalide côté serveur."""


class PayloadTooLargeError(InferenceError):
    """HTTP 413 : trop de commentaires ou commentaire trop long."""


class InvalidRequestError(InferenceError):
    """HTTP 422 : corps refusé par l'API (champs, fil de commentaires…)."""


class ServerError(InferenceError):
    """HTTP 5xx : panne côté serveur, à retenter plus tard."""


class InvalidResponseError(InferenceError):
    """Réponse 2xx illisible (JSON invalide) : aucun résultat n'est inventé."""


class TimeoutError(InferenceError):
    """Dépassement du délai accordé à la requête."""


class UnreachableError(InferenceError):
    """API injoignable (connexion refusée, DNS, réseau)."""


# Traduction des codes HTTP du contrat amont (§ 5) → (classe, cause générique).
_TRADUCTIONS_STATUT: dict[int, tuple[type[InferenceError], str]] = {
    401: (AuthError, "clé d'API absente ou invalide : vérifiez la variable API_KEY côté serveur"),
    403: (AuthError, "accès refusé : la clé d'API n'autorise pas cette route"),
    413: (PayloadTooLargeError, "charge trop grande : réduisez le nombre ou la taille des commentaires"),
    422: (InvalidRequestError, "requête rejetée : vérifiez le titre, le texte et le fil de commentaires"),
}


class InferenceClient:
    """Client minimal de l'API d'inférence (aucune valeur par défaut en dur).

    ``base_url`` et ``api_key`` sont donc **obligatoires** (rangés
    explicitement, jamais cachés dans le code) ; ``timeout`` fixe le
    délai d'attente en secondes. ``transport`` est réservé aux tests
    (``httpx.MockTransport``) : le code applicatif n'y touche pas.
    """

    def __init__(
        self,
        base_url: str,
        api_key: str,
        timeout: float = DEFAUT_TIMEOUT,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not (base_url or "").strip():
            raise ValueError(
                "base_url obligatoire : l'adresse de l'API d'inférence n'a aucune valeur par défaut."
            )
        if not (api_key or "").strip():
            raise ValueError("api_key obligatoire : aucune clé par défaut intégrée au code.")
        if timeout <= 0:
            raise ValueError("timeout doit être un nombre de secondes strictement positif.")
        # Le « / » final est retiré pour que les chemins s'enchaînent correctement.
        self._base_url = base_url.strip().rstrip("/")
        self._api_key = api_key.strip()
        self._timeout = float(timeout)
        self._transport = transport

    # -- Les trois routes du contrat amont (§ 5) -------------------------

    def health(self) -> object:
        """``GET /v1/health`` : sonde de vie, **sans** en-tête de clé (contrat § 5)."""
        return self._executer("GET", "/v1/health", avec_cle=False)

    def model(self) -> object:
        """``GET /v1/model`` : identité du modèle servi (``run_id``, ``version``, ``labels``)."""
        return self._executer("GET", "/v1/model")

    def analyze(self, title: str, comments: list[str], text: str | None = None) -> object:
        """``POST /v1/analyze`` : analyse agrégée d'un post.

        ``comments`` est une liste de chaînes : chaque élément devient
        ``{"text": …}`` (un dict est transmis tel quel, pour un usage
        avancé). Le corps part dans la requête (jamais dans l'URL) et
        n'est ni journalisé ni copié dans un message d'erreur.
        """
        corps = {
            "title": title,
            "text": text,
            "comments": [c if isinstance(c, dict) else {"text": c} for c in comments],
        }
        return self._executer("POST", "/v1/analyze", corps=corps)

    # -- Mécanique interne ----------------------------------------------

    def _executer(
        self,
        methode: str,
        chemin: str,
        corps: dict | None = None,
        avec_cle: bool = True,
    ) -> object:
        """Exécute une requête et traduit statuts et échecs HTTP en erreurs claires.

        L'URL ne contient jamais la clé (elle voyage en en-tête) ni aucun
        texte de commentaire (le corps n'y est pas construit).
        """
        en_tetes = {EN_TETE_CLE: self._api_key} if avec_cle else {}
        try:
            with httpx.Client(
                base_url=self._base_url, timeout=self._timeout, transport=self._transport
            ) as client:
                réponse = client.request(methode, chemin, json=corps, headers=en_tetes)
        except httpx.TimeoutException as exc:
            raise TimeoutError(
                f"délai dépassé ({self._timeout:.0f} s) sur {chemin} : "
                "l'API d'inférence n'a pas répondu à temps"
            ) from exc
        except httpx.HTTPError as exc:
            raise UnreachableError(
                f"API injoignable sur {chemin} : vérifiez l'adresse (FASOPULSE_API_URL) "
                "et que le service est démarré"
            ) from exc

        statut = réponse.status_code
        if statut >= 400:
            cause_familiale = (
                (ServerError, "erreur interne de l'API (à retenter plus tard)")
                if statut >= 500
                else (InvalidRequestError, "réponse inattendue de l'API")
            )
            classe, cause = _TRADUCTIONS_STATUT.get(statut, cause_familiale)
            raise classe(f"l'API a répondu {statut} ({cause})")
        try:
            return réponse.json()
        except ValueError as exc:
            raise InvalidResponseError(
                f"l'API a répondu {statut} mais la réponse n'est pas du JSON lisible"
            ) from exc
