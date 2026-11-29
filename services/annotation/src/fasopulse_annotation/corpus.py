"""Étape 1 — charger les corpus **anonymisés** à annoter.

On fusionne plusieurs dossiers ``data/anonymized/<corpus>/`` (``posts.jsonl`` +
``comments.jsonl``). Un même article (même ``post_id``) peut figurer dans deux
corpus (ex. D1 et la collecte 2026) : on garde celui du **premier** dossier
donné, d'où l'ordre conseillé « collecte récente d'abord ».

Garde-fou : un corpus dont un auteur n'est pas un pseudonyme ``auteur_<12 hexa>``
est refusé — on n'annote jamais de données non anonymisées (DECISIONS §6).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from fasopulse_common import Comment, Post, group_by_post, read_jsonl

_PSEUDONYM_RE = re.compile(r"^auteur_[0-9a-f]{12}$")


class CorpusError(ValueError):
    """Corpus absent, incomplet ou non anonymisé."""
    pass


@dataclass
class Corpus:
    """Corpus anonymisé chargé en mémoire : posts, fils de commentaires et dossier d'origine."""
    posts: dict[str, Post] = field(default_factory=dict)
    comments: dict[str, list[Comment]] = field(default_factory=dict)  # post_id → fil, ordre d'origine
    origin: dict[str, str] = field(default_factory=dict)  # post_id → nom du dossier source

    def comment_index(self) -> dict[str, Comment]:
        """Index ``comment_id → Comment`` sur tous les fils."""
        return {c.comment_id: c for thread in self.comments.values() for c in thread}


def load_corpora(dirs: Sequence[Path | str]) -> Corpus:
    """Charge un ou plusieurs dossiers anonymisés (le premier l'emporte pour un même post).

    Refuse un corpus dont un auteur n'est pas pseudonymisé (``CorpusError``).
    """
    corpus = Corpus()
    for d in (Path(str(x).replace("\\", "/")) for x in dirs):  # plan écrit sous Windows, lu ailleurs
        posts_file, comments_file = d / "posts.jsonl", d / "comments.jsonl"
        if not posts_file.is_file() or not comments_file.is_file():
            raise CorpusError(f"{d} : posts.jsonl et comments.jsonl attendus")
        comments = read_jsonl(comments_file, Comment)
        raw = sum(1 for c in comments if c.author is not None and not _PSEUDONYM_RE.match(c.author))
        if raw:
            raise CorpusError(f"{d} : {raw} auteur(s) non pseudonymisé(s) — anonymiser d'abord "
                              "(python -m fasopulse_anonymizer)")
        threads = group_by_post(comments)
        for post in read_jsonl(posts_file, Post):
            if post.post_id in corpus.posts:
                continue  # le premier dossier l'emporte
            corpus.posts[post.post_id] = post
            corpus.comments[post.post_id] = threads.get(post.post_id, [])
            corpus.origin[post.post_id] = d.name
    return corpus
