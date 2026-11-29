"""Conversion des anciens corpus D1 / D3 (ancien collecteur Scrapy) → schéma commun.

Format d'entrée (liste JSON) :
``{"url", "article": {"titre", "date", "summary", "contenu"}, "commentaires": [{"auteur", "date", "content"}]}``

Choix de conversion :
- ``post_id = "lefaso:<id>"`` tiré de l'URL (même id que la nouvelle collecte :
  un article présent dans les deux corpus est reconnaissable ; la nouvelle
  collecte doit alors être préférée, car elle a les fils et des commentaires à jour) ;
- ``hierarchy = flat`` : l'ancien collecteur n'a jamais relevé les réponses ;
- ``text`` = chapô (``summary``, sauf le bouche-trou « Pas de Résumé ») + ``contenu`` ;
- ``published_at = None`` : la date d'article n'a pas été collectée (sélecteur
  défaillant) ; ``section_id = None`` : rubrique inconnue ;
- commentaires : date = horodatage Unix (secondes, UTC = heure du Burkina) ;
  ``comment_id = "<post_id>:L<12 hexa>"`` — empreinte stable, préfixe ``L`` =
  « legacy » (pas d'id natif dans ces corpus) ;
- **doublons** : même auteur + même texte dans un article = un seul commentaire
  (le premier). Mesuré : 81 cas dans D3, 118 dans D1, presque tous des
  re-publications à quelques minutes ou heures d'intervalle ; les garder
  compterait deux fois la même opinion. Commentaire **anonyme** : la date entre
  dans la clé (deux « Merci » anonymes ne sont pas forcément la même personne) ;
- articles en double (même id) : fusionnés ; commentaires vides : retirés.
  Tout est compté dans le rapport.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Iterable

from fasopulse_common import Comment, Hierarchy, Post, Source, validate_thread

from .parser import article_url, clean_block, clean_inline

_ARTICLE_ID_RE = re.compile(r"article(\d+)")
NO_SUMMARY = {"pas de résumé", "pas de resume"}


def _comment_id(post_id: str, author: str | None, ts: int | None, text: str) -> str:
    who = " ".join(author.split()).casefold() if author else f"anonyme@{ts if ts is not None else ''}"
    key = f"{who}\x1f{text}".encode("utf-8")
    return f"{post_id}:L{hashlib.sha1(key).hexdigest()[:12]}"


def _post_text(article: dict[str, Any]) -> str | None:
    summary = clean_block(article.get("summary") or "")
    body = clean_block(article.get("contenu") or "")
    if summary.casefold() in NO_SUMMARY or (summary and summary[:80] in body):
        summary = ""
    text = "\n".join(p for p in (summary, body) if p)
    return text or None


def convert_legacy(records: Iterable[dict[str, Any]]) -> tuple[list[Post], list[Comment], dict]:
    """Convertit les enregistrements D1/D3 en ``Post``/``Comment`` (fils plats).

    Les re-publications (même auteur et même texte) sont dédoublonnées ;
    renvoie aussi un rapport de comptes.
    """
    report = Counter()
    posts: dict[str, Post] = {}
    comments: dict[str, list[Comment]] = {}
    seen: dict[str, set[str]] = {}

    for rec in records:
        report["records"] += 1
        m = _ARTICLE_ID_RE.search(rec.get("url") or "")
        if not m:
            report["records_sans_id"] += 1
            continue
        post_id = f"lefaso:{m.group(1)}"
        article = rec.get("article") or {}
        if post_id in posts:
            report["articles_fusionnes"] += 1
        else:
            posts[post_id] = Post(
                post_id=post_id, source=Source.LEFASO, title=clean_inline(article.get("titre") or ""),
                hierarchy=Hierarchy.FLAT, url=article_url(m.group(1)), text=_post_text(article),
            )
            comments[post_id], seen[post_id] = [], set()
        for raw in rec.get("commentaires") or []:
            report["commentaires_lus"] += 1
            text = clean_block(raw.get("content") or "")
            if not text:
                report["commentaires_vides_retires"] += 1
                continue
            author = clean_inline(raw.get("auteur") or "") or None
            ts = raw.get("date") if isinstance(raw.get("date"), int) and not isinstance(raw.get("date"), bool) else None
            if ts is None:
                report["commentaires_sans_date"] += 1
            cid = _comment_id(post_id, author, ts, text)
            if cid in seen[post_id]:
                report["doublons_retires"] += 1
                continue
            seen[post_id].add(cid)
            comments[post_id].append(Comment(
                comment_id=cid, post_id=post_id, text=text, author=author,
                created_at=datetime.fromtimestamp(ts, timezone.utc) if ts is not None else None,
            ))

    out_posts, out_comments = list(posts.values()), []
    for post in out_posts:
        validate_thread(post, comments[post.post_id])
        out_comments.extend(comments[post.post_id])
    report["articles"], report["commentaires"] = len(out_posts), len(out_comments)
    report["articles_sans_commentaire"] = sum(1 for p in out_posts if not comments[p.post_id])
    return out_posts, out_comments, dict(report)
