"""Lecture et écriture JSONL (un objet du schéma par ligne, UTF-8).

Disposition conseillée d'un corpus : ``posts.jsonl``, ``comments.jsonl``,
``annotations.jsonl`` dans un même dossier de ``data/``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator, Protocol, TypeVar, Union

from .schema import SchemaError

PathLike = Union[str, Path]


class _Serializable(Protocol):
    def to_dict(self) -> dict: ...


T = TypeVar("T")


def write_jsonl(path: PathLike, records: Iterable[_Serializable]) -> int:
    """Écrit les enregistrements (écrase le fichier) ; renvoie leur nombre."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def iter_jsonl(path: PathLike, cls: type[T]) -> Iterator[T]:
    """Lit ``cls.from_dict`` ligne à ligne ; ignore les lignes vides.

    Les erreurs citent le fichier et le numéro de ligne, jamais le contenu.
    """
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SchemaError(f"{path.name}:{lineno} : JSON invalide (colonne {exc.colno})") from None
            try:
                yield cls.from_dict(data)  # type: ignore[attr-defined]
            except SchemaError as exc:
                raise SchemaError(f"{path.name}:{lineno} : {exc}") from None


def read_jsonl(path: PathLike, cls: type[T]) -> list[T]:
    """Lit tout le fichier en liste d'objets ``cls`` (voir :func:`iter_jsonl`)."""
    return list(iter_jsonl(path, cls))
