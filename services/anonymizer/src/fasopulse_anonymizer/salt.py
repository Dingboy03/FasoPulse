"""Étape 1 — le sel : la clé secrète de la pseudonymisation.

Le sel est une chaîne aléatoire connue de vous seul. Il est lu dans la variable
d'environnement ``ANONYMIZATION_SALT``, ou à défaut dans le fichier ``.env`` à la
racine du dépôt (ignoré par git). Il n'est **jamais** écrit dans le code.

Pourquoi c'est important :
- **même sel → mêmes pseudonymes** : un auteur garde le même pseudonyme d'une
  collecte à l'autre (D1, D3, collecte 2026…). Changer de sel casse ce lien ;
- **sel secret → pseudonymes non réversibles** : sans le sel, impossible de
  recalculer le pseudonyme d'un nom connu. Si le sel fuit, quelqu'un qui a une
  liste de noms peut retrouver qui est qui : le sel se protège comme un mot de passe.

Générer un sel :  python -c "import secrets; print(secrets.token_hex(32))"
"""
from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path

SALT_ENV_VAR = "ANONYMIZATION_SALT"
MIN_SALT_LENGTH = 16
#: Valeurs d'exemple de ``.env.example`` : refusées pour éviter un sel public.
PLACEHOLDER_PREFIXES = ("changez-moi", "remplacez-moi")


class SaltError(RuntimeError):
    """Sel absent, trop court ou resté à la valeur d'exemple."""


def _read_dotenv(path: Path) -> dict[str, str]:
    """Lecteur minimal de ``.env`` (``CLE=valeur``, ``#`` = commentaire)."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def load_salt(dotenv_path: Path | str = ".env", environ: dict[str, str] | None = None) -> str:
    """Renvoie le sel validé ; lève ``SaltError`` avec la marche à suivre sinon."""
    environ = os.environ if environ is None else environ
    salt = (environ.get(SALT_ENV_VAR) or _read_dotenv(Path(dotenv_path)).get(SALT_ENV_VAR) or "").strip()
    how = ('générez-en un avec : python -c "import secrets; print(secrets.token_hex(32))" '
           f"puis mettez {SALT_ENV_VAR}=<valeur> dans .env (copie de .env.example)")
    if not salt:
        raise SaltError(f"{SALT_ENV_VAR} introuvable ; {how}")
    if salt.lower().startswith(PLACEHOLDER_PREFIXES):
        raise SaltError(f"{SALT_ENV_VAR} vaut encore l'exemple de .env.example ; {how}")
    if len(salt) < MIN_SALT_LENGTH:
        raise SaltError(f"{SALT_ENV_VAR} trop court ({len(salt)} < {MIN_SALT_LENGTH} caractères) ; {how}")
    return salt


def salt_fingerprint(salt: str) -> str:
    """Empreinte courte du sel, publiable : permet de vérifier que deux corpus
    ont été anonymisés avec le **même** sel, sans révéler le sel."""
    return hmac.new(salt.encode("utf-8"), b"fasopulse:fingerprint", hashlib.sha256).hexdigest()[:8]
