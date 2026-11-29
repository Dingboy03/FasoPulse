"""Téléchargeur poli et stockage local des pages brutes.

Politique de collecte (voir le README du collecteur) : 1 requête à la fois, ≥ 3 s entre deux requêtes,
UA ``FasoPulse-research/0.1``, aucune session ni cookie, **arrêt immédiat** sur
401/403/429/503 ou page de captcha / défi anti-robot. Aucun contournement.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator

USER_AGENT = "FasoPulse-research/0.1"
MIN_INTERVAL_S = 3.0
BLOCK_STATUSES = frozenset({401, 403, 429, 503})
BLOCK_MARKERS = ("captcha", "cf-challenge", "challenge-platform", "attention required",
                 "access denied", "are you a robot", "êtes-vous un robot")


class StopCollection(RuntimeError):
    """Blocage détecté : la collecte doit s'arrêter, sans nouvel essai."""


class FetchError(RuntimeError):
    """Échec ponctuel (réseau, 5xx hors 503) : la page est ignorée."""


@dataclass(frozen=True)
class Response:
    """Réponse HTTP minimale (statut, texte, URL finale)."""
    status: int
    text: str
    url: str


Transport = Callable[[str, dict, float], Response]


def requests_transport(url: str, headers: dict, timeout: float) -> Response:
    """Transport HTTP réel (``requests``), remplaçable par un faux dans les tests."""
    import requests  # import tardif : les tests n'en ont pas besoin

    r = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
    if "charset" not in r.headers.get("content-type", "").lower():
        r.encoding = "utf-8"
    return Response(r.status_code, r.text, r.url)


class PoliteFetcher:
    """Client HTTP poli : intervalle minimal entre requêtes, arrêt sur 403/429/captcha."""
    def __init__(
        self,
        min_interval: float = MIN_INTERVAL_S,
        timeout: float = 30.0,
        transport: Transport = requests_transport,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if min_interval < MIN_INTERVAL_S:
            raise ValueError(f"min_interval ≥ {MIN_INTERVAL_S} s exigé (politique de collecte)")
        self.min_interval, self.timeout = min_interval, timeout
        self._transport, self._clock, self._sleep = transport, clock, sleep
        self._last: float | None = None
        self.requests = 0

    def get(self, url: str) -> Response | None:
        """Page, ou ``None`` si 404. ``StopCollection`` si blocage."""
        if self._last is not None:
            wait = self._last + self.min_interval - self._clock()
            if wait > 0:
                self._sleep(wait)
        headers = {"User-Agent": USER_AGENT, "Accept-Language": "fr"}
        try:
            resp = self._transport(url, headers, self.timeout)
        except Exception as exc:  # réseau, délai…
            raise FetchError(f"{type(exc).__name__} sur {url}") from None
        finally:
            self._last = self._clock()
            self.requests += 1
        if resp.status in BLOCK_STATUSES:
            raise StopCollection(f"HTTP {resp.status} sur {url} : arrêt immédiat")
        head = resp.text[:50000].lower()
        if any(marker in head for marker in BLOCK_MARKERS):
            raise StopCollection(f"page de défi anti-robot sur {url} : arrêt immédiat")
        if resp.status == 404:
            return None
        if resp.status >= 400:
            raise FetchError(f"HTTP {resp.status} sur {url}")
        return resp

    def get_text(self, url: str) -> str | None:
        """Texte de la page, ou ``None`` si elle est absente (404)."""
        resp = self.get(url)
        return None if resp is None else resp.text


class HtmlStore:
    """Pages article brutes : ``<root>/html/article<ID>.html`` + ``.json`` (url, date de collecte).

    Contient des données personnelles : uniquement sous ``data/`` (ignoré par git).
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.html_dir = self.root / "html"

    def _html(self, article_id: str) -> Path:
        return self.html_dir / f"article{article_id}.html"

    def has(self, article_id: str) -> bool:
        """Vrai si la page de l'article est déjà entièrement enregistrée."""
        return self._html(article_id).exists()

    def is_missing(self, article_id: str) -> bool:
        """Vrai si l'article a été noté absent (404) lors d'un passage précédent."""
        return self._html(article_id).with_suffix(".missing").exists()

    def mark_missing(self, article_id: str) -> None:
        """404 : noté pour ne pas être redemandé à chaque reprise."""
        self.html_dir.mkdir(parents=True, exist_ok=True)
        self._html(article_id).with_suffix(".missing").write_text("404\n", encoding="utf-8")

    def save(self, article_id: str, html: str, url: str, collected_at: datetime) -> None:
        """Écriture atomique : une coupure en cours d'écriture ne laisse jamais de page tronquée.

        La page n'« existe » (``has``) qu'une fois entièrement écrite ; sinon elle
        sera simplement retéléchargée à la reprise.
        """
        self.html_dir.mkdir(parents=True, exist_ok=True)
        final = self._html(article_id)
        meta = {"article_id": article_id, "url": url, "collected_at": collected_at.isoformat()}
        final.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
        tmp = final.with_suffix(".html.part")
        tmp.write_text(html, encoding="utf-8", newline="")
        os.replace(tmp, final)

    def load(self, article_id: str) -> tuple[str, datetime]:
        """Relit une page enregistrée et sa date de collecte."""
        path = self._html(article_id)
        return path.read_text(encoding="utf-8"), _collected_at(path)

    def ids(self) -> list[str]:
        """Identifiants des articles enregistrés, triés numériquement."""
        if not self.html_dir.exists():
            return []
        return sorted((p.stem[len("article"):] for p in self.html_dir.glob("article*.html")), key=int)


def _collected_at(html_path: Path) -> datetime:
    meta = html_path.with_suffix(".json")
    if meta.exists():
        return datetime.fromisoformat(json.loads(meta.read_text(encoding="utf-8"))["collected_at"])
    return datetime.fromtimestamp(html_path.stat().st_mtime, tz=timezone.utc)


def iter_html_files(directory: Path | str) -> Iterator[tuple[Path, datetime]]:
    """Fichiers ``*.html`` d'un dossier quelconque (ex. ``data/diagnostic``) et leur date de collecte."""
    for path in sorted(Path(directory).glob("*.html")):
        yield path, _collected_at(path)


class Queue:
    """File d'articles à télécharger (JSONL en ajout seul) : ``article_id``, ``via``."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def load(self) -> dict[str, str]:
        """File courante : ``article_id → via`` (la première source l'emporte)."""
        items: dict[str, str] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    items.setdefault(rec["article_id"], rec.get("via", ""))
        return items

    def add(self, article_ids: list[str], via: str, counts: dict[str, int] | None = None) -> int:
        """Ajoute les ids absents ; ``counts`` = commentaires annoncés dans la liste (facultatif)."""
        existing = self.load()
        new = [a for a in article_ids if a not in existing]
        if new:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as fh:
                for aid in new:
                    rec = {"article_id": aid, "via": via}
                    if counts and aid in counts:
                        rec["listed_comments"] = counts[aid]
                    fh.write(json.dumps(rec) + "\n")
        return len(new)
