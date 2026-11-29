"""Fils de discussion : index, profondeurs et validation d'un post.

Toutes les fonctions travaillent sur les commentaires d'**un seul post**
(voir ``group_by_post`` pour découper un corpus).
"""
from __future__ import annotations

from dataclasses import replace
from typing import Iterable, Sequence

from .schema import Comment, Hierarchy, Post


class ThreadError(ValueError):
    """Fil de discussion incohérent (parent absent, cycle, profondeur fausse…)."""


def group_by_post(comments: Iterable[Comment]) -> dict[str, list[Comment]]:
    """Regroupe des commentaires par ``post_id`` en conservant l'ordre d'entrée."""
    groups: dict[str, list[Comment]] = {}
    for comment in comments:
        groups.setdefault(comment.post_id, []).append(comment)
    return groups


def index_by_id(comments: Iterable[Comment]) -> dict[str, Comment]:
    """Index ``comment_id → Comment`` ; lève ``ThreadError`` sur un doublon d'id."""
    index: dict[str, Comment] = {}
    for comment in comments:
        if comment.comment_id in index:
            raise ThreadError(f"comment_id en double : {comment.comment_id}")
        index[comment.comment_id] = comment
    return index


def children_of(comments: Iterable[Comment]) -> dict[str | None, list[Comment]]:
    """Enfants directs par ``parent_id`` (clé ``None`` : racines), ordre d'entrée."""
    children: dict[str | None, list[Comment]] = {}
    for comment in comments:
        children.setdefault(comment.parent_id, []).append(comment)
    return children


def compute_depths(comments: Sequence[Comment]) -> list[Comment]:
    """Recalcule ``depth`` à partir de ``parent_id`` (racine : 0).

    L'ordre des commentaires est indifférent (un enfant peut précéder son
    parent). Lève ``ThreadError`` si un parent est absent ou en cas de cycle.
    Renvoie de nouveaux objets, dans l'ordre d'entrée.
    """
    index = index_by_id(comments)
    depths: dict[str, int] = {}

    for comment in comments:
        path: list[str] = []
        seen: set[str] = set()
        current = comment.comment_id
        while current not in depths:
            if current in seen:
                raise ThreadError(f"cycle détecté autour de {current}")
            seen.add(current)
            parent = index[current].parent_id
            if parent is None:
                depths[current] = 0
                break
            if parent not in index:
                raise ThreadError(f"{current} : parent {parent} absent du fil")
            path.append(current)
            current = parent
        base = depths[current]
        for offset, node in enumerate(reversed(path), start=1):
            depths[node] = base + offset

    return [replace(c, depth=depths[c.comment_id]) for c in comments]


def validate_thread(post: Post, comments: Sequence[Comment]) -> None:
    """Vérifie la cohérence des commentaires d'un post ; lève ``ThreadError``.

    - ids uniques, tous rattachés à ``post.post_id`` ;
    - ``FLAT`` : ``parent_id`` et ``depth`` à ``None`` partout ;
    - ``NESTED`` : ``depth`` renseigné, parent présent dans le même post,
      ``depth = depth(parent) + 1`` (ce qui exclut les cycles).
    """
    index = index_by_id(comments)
    for comment in comments:
        if comment.post_id != post.post_id:
            raise ThreadError(f"{comment.comment_id} : rattaché à un autre post ({comment.post_id})")

    if post.hierarchy is Hierarchy.FLAT:
        for comment in comments:
            if comment.parent_id is not None or comment.depth is not None:
                raise ThreadError(
                    f"{comment.comment_id} : post à hiérarchie plate, parent_id et depth doivent être None"
                )
        return

    for comment in comments:
        if comment.depth is None:
            raise ThreadError(f"{comment.comment_id} : depth manquant (appeler compute_depths)")
    for comment in comments:
        if comment.parent_id is None:
            continue  # depth == 0 garanti par Comment
        parent = index.get(comment.parent_id)
        if parent is None:
            raise ThreadError(f"{comment.comment_id} : parent {comment.parent_id} absent du post")
        if comment.depth != parent.depth + 1:  # type: ignore[operator]
            raise ThreadError(
                f"{comment.comment_id} : depth {comment.depth} incohérent (parent à {parent.depth})"
            )
