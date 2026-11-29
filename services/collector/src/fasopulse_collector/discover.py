"""Découverte d'articles : rubriques, pages de liste paginées, flux RSS.

Gabarit des pages de rubrique (validé le 2026-10-27 sur ``rubrique4``) :

- liste principale : 20 articles par page, titres en ``h3 > a`` ; l'encadré
  latéral (``div.left_events``, titres ``h4``) et le menu sont ignorés ;
- pagination : ``ul.pagination_page`` → ``spip.php?rubrique4&debut_articles=20``,
  …, jusqu'à la dernière page (ex. ``debut_articles=44380`` pour Société) ;
- les pages sont lues **par décalage croissant** (récent → ancien) ;
- à côté de chaque titre : ``<script>wr('N', 'spip.php?article<ID>#forum')</script>``
  où ``N`` = nombre de commentaires, et ``abbr.published[title]`` = date ISO.
  **Compteur NON fiable** (mesuré le 2026-10-27 sur 20 articles Politique) :
  valeur figée, 15 annoncés pour 59 réels ; « > 0 » est toujours juste (4/4),
  mais « 0 » rate 7 des 11 articles commentés. Il est enregistré
  (``listed_comments`` dans la file) mais ``min_comments`` est déconseillé.
- les liens de sous-rubriques portent parfois la date de mise à jour de la
  rubrique (« Documents 2025-09-03 12:20:24 ») : retirée du libellé.

Repli si aucune liste ``h3`` n'est trouvée : tous les liens d'articles hors
encadré latéral.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from urllib.parse import urljoin, urldefrag

from bs4 import BeautifulSoup

from .dates import TZ
from .parser import BASE_URL, clean_inline

_ARTICLE_RE = re.compile(r"(?<![A-Za-z_])article(\d+)(?!\d)")
_RUBRIQUE_RE = re.compile(r"rubrique(\d+)")
_DEBUT_RE = re.compile(r"[?&]debut_[a-z_]+=\d+")
_WR_RE = re.compile(r"wr\(\s*'(\d+)'\s*,\s*'[^']*article(\d+)")
_TRAILING_DATE_RE = re.compile(r"\s*\d{4}-\d{2}-\d{2}(?:\s+\d{2}:\d{2}(?::\d{2})?)?$")
_FIRST_PAGE_RE = re.compile(r"[?&]debut_[a-z_]+=0(?!\d)")  # = page 1


def page_offset(url: str) -> int:
    """Décalage ``debut_*`` d'une URL de liste (0 pour la première page)."""
    m = re.search(r"[?&]debut_[a-z_]+=(\d+)", url)
    return int(m.group(1)) if m else 0


def rubric_url(rubric_id: str) -> str:
    """URL de la page d'une rubrique lefaso.net."""
    return f"{BASE_URL}spip.php?rubrique{rubric_id}"


def _article_id(href: str) -> str | None:
    m = _ARTICLE_RE.search(href)
    return m.group(1) if m else None


def parse_rubrics(html: str) -> dict[str, str]:
    """Rubriques citées dans une page : ``id → libellé`` (libellé le plus fréquent)."""
    names: dict[str, Counter] = {}
    for a in BeautifulSoup(html, "lxml").find_all("a", href=_RUBRIQUE_RE):
        if _DEBUT_RE.search(a["href"]):
            continue
        name = _TRAILING_DATE_RE.sub("", clean_inline(a.get_text(" ")))
        if name:
            names.setdefault(_RUBRIQUE_RE.search(a["href"]).group(1), Counter())[name] += 1
    return {rid: c.most_common(1)[0][0] for rid, c in sorted(names.items(), key=lambda x: int(x[0]))}


@dataclass
class ListingPage:
    """Liens extraits d'une page de rubrique (articles, pages suivantes, sous-rubriques)."""
    article_ids: list[str]
    page_urls: list[str]
    rubric_ids: list[str]
    comment_counts: dict[str, int] = field(default_factory=dict)  # id → nb annoncé dans la liste


def parse_listing(html: str, rubric_id: str, page_url: str | None = None) -> ListingPage:
    """Liens d'une page de rubrique : articles, pages suivantes, sous-rubriques."""
    base = page_url or rubric_url(rubric_id)
    soup = BeautifulSoup(html, "lxml")
    articles, pages, rubrics = [], [], []
    main = [a for h in soup.find_all("h3") for a in h.find_all("a", href=True)]
    if not any(_article_id(a["href"]) for a in main):
        main = [a for a in soup.find_all("a", href=True) if a.find_parent(class_="left_events") is None]
    for a in main:
        aid = _article_id(a["href"])
        if aid and aid not in articles:
            articles.append(aid)
    counts: dict[str, int] = {}
    for script in soup.find_all("script"):
        for n, aid in _WR_RE.findall(script.get_text()):
            counts.setdefault(aid, int(n))
    for a in soup.find_all("a", href=True):
        href = a["href"]
        if _article_id(href):
            continue
        m = _RUBRIQUE_RE.search(href)
        if not m:
            continue
        if m.group(1) == rubric_id and _DEBUT_RE.search(href) and not _FIRST_PAGE_RE.search(href):
            url = urldefrag(urljoin(base, href))[0]
            if url not in pages:
                pages.append(url)
        elif m.group(1) != rubric_id and m.group(1) not in rubrics:
            rubrics.append(m.group(1))
    return ListingPage(articles, pages, rubrics, {a: counts[a] for a in articles if a in counts})


@dataclass(frozen=True)
class FeedItem:
    """Entrée du flux RSS : identifiant d'article et date de publication."""
    article_id: str
    published_at: datetime | None


def parse_rss(xml: str) -> list[FeedItem]:
    """Flux ``spip.php?page=backend`` : id d'article et ``dc:date``."""
    items = []
    for item in BeautifulSoup(xml, "xml").find_all("item"):
        link = item.find("link")
        aid = _article_id(link.get_text(strip=True)) if link else None
        if not aid:
            continue
        date = item.find("date")
        published = None
        if date:
            text = date.get_text(strip=True).replace("Z", "+00:00")
            try:
                published = datetime.fromisoformat(text).astimezone(TZ)
            except ValueError:
                published = None
        items.append(FeedItem(aid, published))
    return items


@dataclass
class ListingCrawler:
    """Parcourt les pages d'une rubrique jusqu'au quota d'articles nouveaux.

    ``fetch(url) -> str | None`` est fourni par l'appelant (``PoliteFetcher``).
    """

    rubric_id: str
    quota: int
    max_pages: int = 200
    already: set[str] = field(default_factory=set)  # ids déjà en file (toutes rubriques)
    min_comments: int = 0  # ignorer les articles annoncés avec moins de commentaires (compteur inconnu : gardé)
    counts: dict[str, int] = field(default_factory=dict)  # rempli pendant run() : compteurs lus

    def run(self, fetch) -> tuple[list[str], int, list[str]]:
        """Renvoie (nouveaux ids, pages lues, sous-rubriques vues)."""
        todo, done = [rubric_url(self.rubric_id)], set()
        seen_here: set[str] = set()
        found: list[str] = []
        subrubrics: list[str] = []
        while todo and len(found) < self.quota and len(done) < self.max_pages:
            url = todo.pop(0)
            if url in done:
                continue
            done.add(url)
            html = fetch(url)
            if html is None:
                continue
            page = parse_listing(html, self.rubric_id, url)
            for aid in page.article_ids:
                if aid in seen_here:
                    continue  # encadré répété d'une page à l'autre
                seen_here.add(aid)
                if aid in page.comment_counts:
                    self.counts[aid] = page.comment_counts[aid]
                    if page.comment_counts[aid] < self.min_comments:
                        continue
                if aid not in self.already and len(found) < self.quota:
                    found.append(aid)
            for rid in page.rubric_ids:
                if rid not in subrubrics:
                    subrubrics.append(rid)
            todo.extend(u for u in page.page_urls if u not in done and u not in todo)
            todo.sort(key=page_offset)  # récent → ancien, même si la dernière page est citée
        return found, len(done), subrubrics
