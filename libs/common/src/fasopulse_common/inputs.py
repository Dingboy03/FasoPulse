"""Construction des entrées du classifieur de position.

- v1 : contexte = titre ; cible = commentaire ;
- v2 : contexte = titre + commentaire parent ; cible = commentaire.

Le contexte et la cible sont rendus séparément pour être passés au tokenizer
en paire de séquences. v2 est refusée sur un post ``FLAT`` (filiation perdue) :
un commentaire « sans parent » y serait indiscernable d'une racine.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence

from .schema import Comment, Hierarchy, Post
from .tree import index_by_id

DEFAULT_SEPARATOR = " | "


class InputVersion(str, Enum):
    """Version de l'entrée modèle : v1 = titre + commentaire ; v2 = titre + parent + commentaire."""
    V1 = "v1"
    V2 = "v2"


@dataclass(frozen=True)
class ModelInput:
    """Paire (contexte, cible) prête pour le tokenizer.

    ``context_parts`` vaut ``(titre,)`` en v1 et ``(titre, parent)`` en v2 ;
    ``target`` est le texte du commentaire à classer.
    """
    comment_id: str
    version: InputVersion
    context_parts: tuple[str, ...]  # (titre,) ou (titre, parent)
    target: str

    @property
    def has_parent(self) -> bool:
        """Vrai si le contexte contient le commentaire parent (entrée v2 d'une réponse)."""
        return len(self.context_parts) > 1

    def context(self, sep: str = DEFAULT_SEPARATOR) -> str:
        """Contexte joint en une chaîne, parties séparées par ``sep``."""
        return sep.join(self.context_parts)


def normalize_text(text: str) -> str:
    """Espaces normalisés (retours à la ligne, tabulations, ``&nbsp;`` décodé)."""
    return " ".join(text.split())


def build_input(
    post: Post,
    comment: Comment,
    version: InputVersion | str,
    index: Mapping[str, Comment] | None = None,
) -> ModelInput:
    """Entrée d'un commentaire. ``index`` (``index_by_id``) est requis en v2."""
    version = InputVersion(version)
    if comment.post_id != post.post_id:
        raise ValueError(f"{comment.comment_id} : n'appartient pas au post {post.post_id}")
    title = normalize_text(post.title)
    target = normalize_text(comment.text)

    if version is InputVersion.V1:
        return ModelInput(comment.comment_id, version, (title,), target)

    if post.hierarchy is Hierarchy.FLAT:
        raise ValueError(f"v2 impossible pour {post.post_id} : filiation perdue (hierarchy=flat)")
    if comment.parent_id is None:
        return ModelInput(comment.comment_id, version, (title,), target)
    if index is None or comment.parent_id not in index:
        raise ValueError(f"{comment.comment_id} : parent introuvable, fournir index_by_id(commentaires)")
    parent_text = normalize_text(index[comment.parent_id].text)
    return ModelInput(comment.comment_id, version, (title, parent_text), target)


def build_inputs(post: Post, comments: Sequence[Comment], version: InputVersion | str) -> list[ModelInput]:
    """Entrées de tous les commentaires d'un post, dans l'ordre d'entrée."""
    index = index_by_id(comments)
    return [build_input(post, c, version, index) for c in comments]
