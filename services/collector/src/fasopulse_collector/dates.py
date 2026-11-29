"""Dates lefaso.net.

- Commentaire : « 18 novembre 2025 11:59 » ; **année omise pour l'année en
  cours** (« 17 octobre 20:13 ») → déduite de la date de collecte.
- Article : « Publié le mardi 18 novembre 2025 à 23h15min ».

Fuseau : Burkina Faso = UTC+0 sans heure d'été ; les dates sont rendues en UTC.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

TZ = timezone.utc

MONTHS = {
    "janvier": 1, "février": 2, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6,
    "juillet": 7, "août": 8, "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11,
    "décembre": 12, "decembre": 12,
}

_COMMENT_RE = re.compile(
    r"^(?P<d>\d{1,2})(?:er)?\s+(?P<m>[^\W\d_]+)\.?\s+(?:(?P<y>\d{4})\s*,?\s+)?(?P<H>\d{1,2})\s*[:h]\s*(?P<M>\d{2})$",
    re.IGNORECASE,
)
_ARTICLE_RE = re.compile(
    r"Publié\s+le\s+(?:[^\W\d_]+\s+)?(?P<d>\d{1,2})(?:er)?\s+(?P<m>[^\W\d_]+)\s+(?P<y>\d{4})"
    r"(?:\s+à\s+(?P<H>\d{1,2})\s*h\s*(?P<M>\d{2}))?",
    re.IGNORECASE,
)
#: Tolérance pour l'inférence de l'année (décalage d'horloge, fuseau).
YEAR_TOLERANCE = timedelta(days=1)


def _norm(text: str) -> str:
    return " ".join(text.replace("\xa0", " ").split())


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=TZ)


def parse_comment_date(raw: str, reference: datetime) -> datetime | None:
    """Date d'un commentaire, ou ``None`` si le libellé est illisible.

    ``reference`` = date de collecte de la page. Année absente : année de la
    référence, ou l'année précédente si la date obtenue serait dans le futur.
    """
    m = _COMMENT_RE.match(_norm(raw))
    if not m:
        return None
    month = MONTHS.get(m["m"].lower())
    if month is None:
        return None
    ref = _aware(reference)
    day, hour, minute = int(m["d"]), int(m["H"]), int(m["M"])
    try:
        if m["y"]:
            return datetime(int(m["y"]), month, day, hour, minute, tzinfo=TZ)
        candidate = datetime(ref.year, month, day, hour, minute, tzinfo=TZ)
        if candidate > ref + YEAR_TOLERANCE:
            candidate = candidate.replace(year=ref.year - 1)
        return candidate
    except ValueError:  # 31 février, 29 février d'une année non bissextile…
        return None


def parse_article_date(text: str) -> datetime | None:
    """Date de publication extraite d'un texte contenant « Publié le … »."""
    m = _ARTICLE_RE.search(_norm(text))
    if not m:
        return None
    month = MONTHS.get(m["m"].lower())
    if month is None:
        return None
    try:
        return datetime(int(m["y"]), month, int(m["d"]), int(m["H"] or 0), int(m["M"] or 0), tzinfo=TZ)
    except ValueError:
        return None
