"""Étape 2 — le pseudonyme d'un auteur.

``pseudonymize("Jean  Ouédraogo", sel)`` → ``"auteur_3f9a…"`` (12 caractères hexa).

- **Normalisation** avant calcul : espaces réduits et casse repliée, pour que
  « Jean Ouédraogo », « jean ouédraogo » et « Jean  Ouédraogo » donnent le même
  pseudonyme. Les accents sont conservés (« Kabore » ≠ « Kaboré »).
- **HMAC-SHA256** (et non un simple ``sha256(sel + nom)``) : c'est la
  construction standard d'empreinte avec clé secrète ; elle reste sûre quelle
  que soit la façon dont sel et nom sont assemblés.
- **12 caractères hexa** = 48 bits : collision improbable pour quelques
  dizaines de milliers d'auteurs, identifiant court et lisible.
"""
from __future__ import annotations

import hashlib
import hmac
import re

PREFIX = "auteur_"
HEX_LENGTH = 12
_PSEUDONYM_RE = re.compile(rf"^{PREFIX}[0-9a-f]{{{HEX_LENGTH}}}$")


def normalize_name(name: str) -> str:
    """Forme canonique d'un nom : espaces réduits, casse repliée."""
    return " ".join(name.split()).casefold()


def pseudonymize(name: str, salt: str) -> str:
    """Pseudonyme stable ``auteur_<12 hexa>`` : HMAC-SHA256 salé du nom normalisé."""
    digest = hmac.new(salt.encode("utf-8"), ("auteur:" + normalize_name(name)).encode("utf-8"), hashlib.sha256)
    return PREFIX + digest.hexdigest()[:HEX_LENGTH]


def is_pseudonym(value: str) -> bool:
    """Vrai si ``value`` est déjà un pseudonyme (évite de hacher deux fois)."""
    return bool(_PSEUDONYM_RE.match(value))
