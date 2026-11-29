"""Motifs de coordonnées (e-mail, URL, téléphone) — une seule source pour tout le dépôt.

Pourquoi ici : l'anonymiseur (remplacement par ``[EMAIL]``, ``[URL]``, ``[TEL]``)
et l'audit de l'export Kaggle (dernier contrôle avant tout envoi hors de la
machine) doivent reconnaître **exactement** les mêmes formats. Deux copies
avaient divergé (l'export avait perdu les numéros ``0X …``) : les deux
services importent désormais ces motifs depuis ce module.

Modifier un motif : ajouter d'abord un cas dans ``tests/test_pii.py``, puis
relancer les tests de ``libs/common``, ``services/anonymizer`` et
``services/training``.
"""
from __future__ import annotations

import re

__all__ = ["EMAIL_RE", "URL_RE", "PHONE_RE", "count_contacts"]

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"']+", re.IGNORECASE)
#: Téléphones : Burkina (+226, 8 chiffres commençant par 5/6/7, ou 0X avec séparateurs)
#: et France (10 chiffres). Volontairement stricts : ni années, ni montants.
PHONE_RE = re.compile(
    r"(?<![\w+])(?:"
    r"(?:\+|00)\s?226[\s.\-]?\d{2}(?:[\s.\-]?\d{2}){3}"   # +226 70 12 34 56
    r"|[5-7]\d(?:[\s.\-]?\d{2}){3}"                        # 70 12 34 56 / 70123456
    r"|0[1-9](?:[\s.\-]\d{2}){3}(?![\s.\-]?\d)"            # 07 12 34 56 (séparateurs obligatoires)
    r"|0[1-9](?:[\s.\-]?\d{2}){4}"                         # 06 12 34 56 78
    r")(?!\w)"
)


def count_contacts(text: str) -> dict[str, int]:
    """Compte les e-mails et téléphones d'un texte (comptes seulement, jamais les valeurs)."""
    return {"emails": len(EMAIL_RE.findall(text)), "phones": len(PHONE_RE.findall(text))}
