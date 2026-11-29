"""Étape 4 — le pipeline : un corpus brut (schéma commun) → un corpus anonymisé.

Pour chaque post :
- ``title`` et ``text`` : coordonnées retirées (``[EMAIL]``, ``[URL]``, ``[TEL]``) ;
  les noms y sont **conservés** (article de presse public, personnalités citées).
- pour chaque commentaire :
  ``author`` → pseudonyme ; ``text`` → coordonnées retirées puis pseudos du fil
  masqués (``[PSEUDO]``).

**Conservé tel quel** : identifiants (``post_id``, ``comment_id``), ``url`` de
l'article, dates, ``parent_id``/``depth``, rubrique. Ils sont nécessaires pour
relier les annotations, re-collecter et reconstruire les fils. Ce corpus reste
**local** (``data/anonymized/``, ignoré par git) : une publication éventuelle
exigerait en plus de hacher les identifiants et de retirer les URL.

Le rapport ne contient que des comptes et l'empreinte du sel.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Iterable, Sequence

from fasopulse_common import Comment, Post, group_by_post

from .pseudonym import is_pseudonym, pseudonymize
from .salt import salt_fingerprint
from .scrub import NameMasker, scrub_contacts


@dataclass
class Report:
    """Rapport agrégé d'une anonymisation (comptes uniquement, publiable)."""
    posts: int = 0
    comments: int = 0
    authors_distinct: int = 0
    anonymous_comments: int = 0
    already_pseudonymized: int = 0
    replacements: Counter = field(default_factory=Counter)  # email, url, tel, pseudo
    comments_changed: int = 0
    salt_fingerprint: str = ""

    def to_dict(self) -> dict:
        """Dictionnaire sérialisable en JSON."""
        return {
            "posts": self.posts, "comments": self.comments,
            "authors_distinct": self.authors_distinct,
            "anonymous_comments": self.anonymous_comments,
            "already_pseudonymized": self.already_pseudonymized,
            "replacements": dict(self.replacements),
            "comments_changed": self.comments_changed,
            "salt_fingerprint": self.salt_fingerprint,
        }


def anonymize_corpus(
    posts: Sequence[Post],
    comments: Sequence[Comment],
    salt: str,
    reference_texts: Iterable[str] = (),
) -> tuple[list[Post], list[Comment], Report]:
    """``reference_texts`` : textes d'articles supplémentaires (autres corpus) pour
    mieux reconnaître les mots courants quand le corpus traité est petit."""
    report = Report(posts=len(posts), comments=len(comments), salt_fingerprint=salt_fingerprint(salt))
    counts = report.replacements
    masker = NameMasker([f"{p.title}\n{p.text or ''}" for p in posts] + list(reference_texts))
    article_of = {p.post_id: f"{p.title}\n{p.text or ''}" for p in posts}

    out_posts = [
        replace(p, title=scrub_contacts(p.title, counts),
                text=None if p.text is None else scrub_contacts(p.text, counts))
        for p in posts
    ]

    authors: set[str] = set()
    out_comments: list[Comment] = []
    by_post = group_by_post(comments)
    for post_id, thread in by_post.items():
        names = [c.author for c in thread if c.author and not is_pseudonym(c.author)]
        to_mask = masker.maskable(names, article_of.get(post_id, ""))
        for c in thread:
            text = masker.mask(scrub_contacts(c.text, counts), to_mask, counts)
            report.comments_changed += text != c.text
            author = c.author
            if author is None:
                report.anonymous_comments += 1
            elif is_pseudonym(author):
                report.already_pseudonymized += 1
            else:
                authors.add(" ".join(author.split()).casefold())
                author = pseudonymize(author, salt)
            out_comments.append(replace(c, text=text, author=author))

    # ordre d'origine conservé
    order = {c.comment_id: i for i, c in enumerate(comments)}
    out_comments.sort(key=lambda c: order[c.comment_id])
    report.authors_distinct = len(authors)
    return out_posts, out_comments, report
