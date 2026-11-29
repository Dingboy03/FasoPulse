"""Parseur d'une page article lefaso.net → ``Post`` + ``Comment`` (schéma commun).

Gabarit (diagnostic du 2026-10-24, confirmé le 2026-10-27) :

- ``link[rel=canonical]`` → ``spip.php?article<ID>`` ;
- fil d'Ariane : ``div`` juste avant ``h1.entry-title`` (liens ``rubrique<N>``) ;
- date : « Publié le … » dans le ``div`` qui suit le titre ;
- corps : ``.article_content`` dont le parent porte ``col-md-8`` ; chapô = ``p``
  qui le précède immédiatement ; légendes ``div.spip_document`` exclues ;
- commentaires : ``ul#navforum > li.forum-fil > div.forum-message`` ; réponses
  dans ``ul`` imbriqués du ``li`` parent ; id = ``id_forum`` du lien « Répondre »
  (id du commentaire lui-même) ; auteur ``.forum-chapo b`` ; date
  ``.forum-chapo font`` ; texte ``.ugccmt-commenttext`` ;
- compteur annoncé : ``h2`` « Vos réactions (N) ».

Hiérarchie : ``nested`` s'il existe au moins une réponse imbriquée, ou si
l'article est publié après ``NESTED_SINCE`` (gabarit imbriqué vérifié) ; sinon
``flat`` (fils 2012-2018 aplatis, filiation perdue). La date pivot réelle entre
2018 et 2025 n'est pas connue : ``NESTED_SINCE`` est volontairement prudent.

Les avertissements ne contiennent jamais de texte de commentaire ni d'auteur.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone

from bs4 import BeautifulSoup, Tag

from fasopulse_common import Comment, Hierarchy, Post, Source, validate_thread

from .dates import parse_article_date, parse_comment_date

BASE_URL = "https://lefaso.net/"
NESTED_SINCE = datetime(2025, 1, 1, tzinfo=timezone.utc)

_ARTICLE_ID_RE = re.compile(r"article(\d+)")
_RUBRIQUE_RE = re.compile(r"rubrique(\d+)")
_FORUM_ID_RE = re.compile(r"id_forum=(\d+)")
_COUNT_RE = re.compile(r"Vos\s+r[ée]actions\s*\((\d+)\)", re.IGNORECASE)
_INVISIBLE = dict.fromkeys(map(ord, "​‌‍‎‏⁠﻿"), None)


class ParseError(ValueError):
    """Page inexploitable (pas un article lefaso, titre absent…)."""


def clean_inline(text: str) -> str:
    """Texte sur une ligne : caractères invisibles retirés, espaces normalisés."""
    return " ".join(text.translate(_INVISIBLE).replace("\xa0", " ").split())


def clean_block(text: str) -> str:
    """Texte multi-lignes : espaces normalisés par ligne, lignes vides retirées."""
    lines = (clean_inline(line) for line in text.split("\n"))
    return "\n".join(line for line in lines if line)


def article_url(native_id: str) -> str:
    """URL canonique d'un article lefaso.net."""
    return f"{BASE_URL}spip.php?article{native_id}"


@dataclass
class ParsedArticle:
    """Résultat du parseur : post, commentaires, compteur annoncé, avertissements."""
    post: Post
    comments: list[Comment]
    announced_count: int | None
    warnings: list[str] = field(default_factory=list)


def _native_id(soup: BeautifulSoup, url: str | None, article_id: str | None) -> str:
    candidates = []
    link = soup.find("link", rel="canonical")
    if link and link.get("href"):
        candidates.append(link["href"])
    if url:
        candidates.append(url)
    for value in candidates:
        m = _ARTICLE_ID_RE.search(value)
        if m:
            return m.group(1)
    if article_id and article_id.isdigit():
        return article_id
    raise ParseError("identifiant d'article introuvable")


def _title_node(soup: BeautifulSoup) -> Tag:
    titles = soup.select("h1.entry-title")
    for h in titles:
        nxt = h.find_next_sibling("div")
        if nxt and "Publié le" in nxt.get_text(" "):
            return h
    real = [h for h in titles if "newsletter" not in h.get_text().lower()]
    if real:
        return real[-1]
    raise ParseError("titre d'article introuvable")


def _breadcrumb(title: Tag) -> tuple[str | None, tuple[str, ...]]:
    crumb = title.find_previous_sibling("div")
    if crumb is None:
        return None, ()
    ids, names = [], []
    for a in crumb.find_all("a", href=_RUBRIQUE_RE):
        name = clean_inline(a.get_text())
        if name:
            ids.append(_RUBRIQUE_RE.search(a["href"]).group(1))
            names.append(name)
    return (ids[-1] if ids else None), tuple(names)


def _body_text(soup: BeautifulSoup) -> str | None:
    bodies = [a for a in soup.select(".article_content") if "col-md-8" in (a.parent.get("class") or [])]
    if not bodies:
        return None
    body = bodies[0]
    parts = []
    chapo = body.find_previous_sibling()
    if chapo is not None and chapo.name == "p":
        parts.append(clean_block(chapo.get_text("\n")))
    body = BeautifulSoup(str(body), "lxml")  # copie : on retire les légendes sans toucher l'original
    for doc in body.select("div.spip_document, div.spip_documents"):
        doc.decompose()
    parts.append(clean_block(body.get_text("\n")))
    text = "\n".join(p for p in parts if p)
    return text or None


def _forum_id(message: Tag) -> str | None:
    link = message.find("a", href=_FORUM_ID_RE)
    if link is not None:
        if link.get("id", "").isdigit():
            return link["id"]
        return _FORUM_ID_RE.search(link["href"]).group(1)
    wrapper = message.find("div", id=re.compile(r"^wrapper_\d+$"))
    if wrapper is not None:
        return wrapper["id"].split("_", 1)[1]
    return None


def parse_article(
    html: str,
    *,
    collected_at: datetime,
    url: str | None = None,
    article_id: str | None = None,
    nested_since: datetime = NESTED_SINCE,
) -> ParsedArticle:
    """Analyse une page article. ``collected_at`` sert à dater les commentaires sans année."""
    if collected_at.tzinfo is None:
        collected_at = collected_at.replace(tzinfo=timezone.utc)
    soup = BeautifulSoup(html, "lxml")
    native = _native_id(soup, url, article_id)
    post_id = f"lefaso:{native}"
    warnings: list[str] = []

    title_node = _title_node(soup)
    title = clean_inline(title_node.get_text())
    section_id, section_path = _breadcrumb(title_node)
    if section_id is None:
        warnings.append("rubrique introuvable")
    subtitle = title_node.find_next_sibling("div")
    published_at = parse_article_date(subtitle.get_text(" ")) if subtitle else None
    if published_at is None:
        warnings.append("date d'article introuvable")
    text = _body_text(soup)
    if text is None:
        warnings.append("corps d'article introuvable")

    # --- commentaires ---------------------------------------------------- #
    comments: list[Comment] = []
    seen: set[str] = set()
    undated = skipped = 0

    def parse_message(message: Tag, parent_id: str | None, depth: int) -> str | None:
        """Lit un ``div.forum-message`` ; renvoie l'identifiant du commentaire ou ``None``."""
        nonlocal undated, skipped
        fid = _forum_id(message)
        if fid is None:
            skipped += 1
            warnings.append("commentaire sans identifiant ignoré")
            return None
        cid = f"{post_id}:{fid}"
        if cid in seen:
            skipped += 1
            warnings.append(f"commentaire en double ignoré ({fid})")
            return None
        seen.add(cid)
        chapo = message.find("div", class_="forum-chapo")
        author = date_raw = None
        if chapo is not None:
            b = chapo.find("b")
            author = clean_inline(b.get_text()) if b else None
            font = chapo.find("font")
            date_raw = clean_inline(font.get_text()) if font else None
        created_at = parse_comment_date(date_raw, collected_at) if date_raw else None
        if created_at is None:
            undated += 1
        body = message.find(class_="ugccmt-commenttext")
        comments.append(Comment(
            comment_id=cid, post_id=post_id,
            text=clean_block(body.get_text("\n")) if body else "",
            parent_id=parent_id, depth=depth,
            author=author or None, created_at=created_at, created_at_raw=date_raw,
        ))
        return cid

    def walk(container: Tag, parent_id: str | None, depth: int) -> None:
        """Parcourt récursivement les ``li`` d'un fil ; l'imbrication DOM donne parent et profondeur."""
        for li in container.find_all("li", recursive=False):
            message = li.find("div", class_="forum-message", recursive=False)
            current, child_depth = parent_id, depth
            if message is not None:
                cid = parse_message(message, parent_id, depth)
                if cid is not None:
                    current, child_depth = cid, depth + 1
            for sub in li.find_all("ul", recursive=False):
                walk(sub, current, child_depth)

    nav = soup.find("ul", id="navforum")
    if nav is not None:
        walk(nav, None, 0)
        in_dom = len(nav.select("div.forum-message"))
        if in_dom != len(comments) + skipped:
            warnings.append(f"arbre incomplet : {len(comments)} lus pour {in_dom} messages dans le DOM")
    if undated:
        warnings.append(f"{undated} commentaire(s) sans date lisible")

    announced = None
    for h2 in soup.find_all("h2"):
        m = _COUNT_RE.search(h2.get_text(" "))
        if m:
            announced = int(m.group(1))
            break
    if announced is not None and announced != len(comments):
        warnings.append(f"compteur annoncé {announced} ≠ {len(comments)} commentaires lus")

    has_replies = any(c.parent_id is not None for c in comments)
    nested = has_replies or (published_at is not None and published_at >= nested_since)
    if not nested:
        comments = [replace(c, parent_id=None, depth=None) for c in comments]

    post = Post(
        post_id=post_id, source=Source.LEFASO, title=title,
        hierarchy=Hierarchy.NESTED if nested else Hierarchy.FLAT,
        url=article_url(native), text=text, published_at=published_at,
        collected_at=collected_at, section_id=section_id, section_path=section_path,
    )
    validate_thread(post, comments)
    return ParsedArticle(post, comments, announced, warnings)
