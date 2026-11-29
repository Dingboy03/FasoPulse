"""Schéma de données commun de FasoPulse.

Trois objets circulent entre les services :

- ``Post`` : un article (lefaso.net) ou une publication (Facebook) ;
- ``Comment`` : un commentaire rattaché à un post, et éventuellement à un parent ;
- ``Annotation`` : la position d'un commentaire, donnée par un annotateur.

Hiérarchie : ``parent_id is None`` ne signifie « commentaire racine » que si
le post est ``Hierarchy.NESTED``. C'est ``Post.hierarchy`` qui tranche :

- ``NESTED`` : ``parent_id`` et ``depth`` sont connus (racine : ``parent_id=None``,
  ``depth=0``) ;
- ``FLAT`` : filiation perdue (lefaso 2012-2018, export Facebook actuel) ;
  ``parent_id`` et ``depth`` valent ``None`` partout.

Champ ``Comment.author`` : nom brut au stade ``data/raw/`` uniquement, remplacé
par un pseudonyme salé par ``services/anonymizer``. Il ne sort jamais d'une API.

Les messages d'erreur ne reprennent jamais le contenu des champs texte
(commentaires, auteurs) : ils restent publiables dans les journaux.
"""
from __future__ import annotations

from dataclasses import MISSING, dataclass, fields
from datetime import datetime
from enum import Enum
from typing import Any, Mapping, TypeVar

SCHEMA_VERSION = 1


class SchemaError(ValueError):
    """Enregistrement invalide au regard du schéma."""


class Source(str, Enum):
    """Plateforme d'origine d'un post."""
    LEFASO = "lefaso"
    FACEBOOK = "facebook"


class Hierarchy(str, Enum):
    """Structure des fils : ``nested`` (filiation connue) ou ``flat`` (filiation perdue)."""
    NESTED = "nested"
    FLAT = "flat"


class Position(str, Enum):
    """Position d'un commentaire par rapport au sujet de l'article (label principal)."""
    FAVORABLE = "favorable"
    DEFAVORABLE = "defavorable"
    NEUTRE = "neutre"
    HORS_SUJET = "hors_sujet"

    @property
    def label(self) -> str:
        """Libellé affichable (français, accentué)."""
        return _POSITION_LABELS[self]


_POSITION_LABELS = {
    Position.FAVORABLE: "Favorable",
    Position.DEFAVORABLE: "Défavorable",
    Position.NEUTRE: "Neutre",
    Position.HORS_SUJET: "Hors-sujet",
}

#: Ordre canonique des positions (affichage, sérialisation, départage).
POSITIONS: tuple[Position, ...] = tuple(Position)


# --------------------------------------------------------------------------- #
# Coercition et validation des champs
# --------------------------------------------------------------------------- #
E = TypeVar("E", bound=Enum)


def _enum(cls: type[E], value: Any, name: str) -> E:
    if isinstance(value, cls):
        return value
    try:
        return cls(value)
    except ValueError:
        allowed = ", ".join(member.value for member in cls)
        raise SchemaError(f"{name} : valeur inconnue (attendu : {allowed})") from None


def _str(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise SchemaError(f"{name} : chaîne attendue, reçu {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise SchemaError(f"{name} : chaîne vide")
    return value


def _opt_str(value: Any, name: str) -> str | None:
    return None if value is None else _str(value, name)


def _opt_datetime(value: Any, name: str) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    if isinstance(value, str):
        text = value.strip()
        if text.endswith(("Z", "z")):  # fromisoformat < 3.11 ne lit pas « Z »
            text = text[:-1] + "+00:00"
        try:
            return datetime.fromisoformat(text)
        except ValueError:
            raise SchemaError(f"{name} : date ISO 8601 invalide") from None
    raise SchemaError(f"{name} : date attendue, reçu {type(value).__name__}")


def _bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise SchemaError(f"{name} : booléen attendu, reçu {type(value).__name__}")
    return value


def _set(obj: Any, name: str, value: Any) -> None:
    object.__setattr__(obj, name, value)


# --------------------------------------------------------------------------- #
# Sérialisation générique
# --------------------------------------------------------------------------- #
T = TypeVar("T")


def _to_dict(obj: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in fields(obj):
        value = getattr(obj, f.name)
        if isinstance(value, Enum):
            value = value.value
        elif isinstance(value, datetime):
            value = value.isoformat()
        elif isinstance(value, tuple):
            value = list(value)
        out[f.name] = value
    return out


def _from_dict(cls: type[T], data: Mapping[str, Any]) -> T:
    if not isinstance(data, Mapping):
        raise SchemaError(f"{cls.__name__} : objet JSON attendu")
    known = {f.name for f in fields(cls)}  # type: ignore[arg-type]
    unknown = sorted(set(data) - known)
    if unknown:
        raise SchemaError(f"{cls.__name__} : champs inconnus {unknown}")
    required = {
        f.name
        for f in fields(cls)  # type: ignore[arg-type]
        if f.default is MISSING and f.default_factory is MISSING
    }
    missing = sorted(required - set(data))
    if missing:
        raise SchemaError(f"{cls.__name__} : champs manquants {missing}")
    return cls(**data)


# --------------------------------------------------------------------------- #
# Objets du schéma
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Post:
    """Article ou publication.

    ``post_id`` est unique dans tout le corpus ; convention : ``"<source>:<id natif>"``
    (ex. ``"lefaso:142395"``). ``title`` peut être vide (publication Facebook
    sans titre : le collecteur y met alors le texte de la publication).

    Rubrique : ``section_id`` est l'identifiant natif de la rubrique la plus
    précise (lefaso : ``"4"`` pour ``spip.php?rubrique4``) ; ``section_path``
    est le chemin de libellés depuis la racine (ex. ``("Actualités", "Société")``).
    """

    post_id: str
    source: Source
    title: str
    hierarchy: Hierarchy
    url: str | None = None
    text: str | None = None
    published_at: datetime | None = None
    collected_at: datetime | None = None
    section_id: str | None = None
    section_path: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _set(self, "post_id", _str(self.post_id, "post_id"))
        _set(self, "source", _enum(Source, self.source, "source"))
        _set(self, "title", _str(self.title, "title", allow_empty=True))
        _set(self, "hierarchy", _enum(Hierarchy, self.hierarchy, "hierarchy"))
        _set(self, "url", _opt_str(self.url, "url"))
        if self.text is not None:
            _set(self, "text", _str(self.text, "text", allow_empty=True))
        _set(self, "published_at", _opt_datetime(self.published_at, "published_at"))
        _set(self, "collected_at", _opt_datetime(self.collected_at, "collected_at"))
        _set(self, "section_id", _opt_str(self.section_id, "section_id"))
        if not isinstance(self.section_path, (list, tuple)):
            raise SchemaError("section_path : liste de chaînes attendue")
        _set(self, "section_path", tuple(_str(v, "section_path") for v in self.section_path))

    def to_dict(self) -> dict[str, Any]:
        """Dictionnaire sérialisable en JSON (énumérations et dates converties)."""
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Post":
        """Construit et valide un ``Post`` ; lève ``SchemaError`` si un champ est invalide."""
        return _from_dict(cls, data)


@dataclass(frozen=True)
class Comment:
    """Commentaire d'un post.

    ``comment_id`` est unique dans tout le corpus ; convention :
    ``"<post_id>:<id natif>"``. ``created_at_raw`` conserve la date telle
    qu'affichée par la source (ex. « 2 j », année omise) pour audit.
    """

    comment_id: str
    post_id: str
    text: str
    parent_id: str | None = None
    depth: int | None = None
    author: str | None = None
    created_at: datetime | None = None
    created_at_raw: str | None = None

    def __post_init__(self) -> None:
        _set(self, "comment_id", _str(self.comment_id, "comment_id"))
        _set(self, "post_id", _str(self.post_id, "post_id"))
        _set(self, "text", _str(self.text, "text", allow_empty=True))
        _set(self, "parent_id", _opt_str(self.parent_id, "parent_id"))
        if self.parent_id == self.comment_id:
            raise SchemaError("parent_id : un commentaire ne peut pas être son propre parent")
        if self.depth is not None:
            if isinstance(self.depth, bool) or not isinstance(self.depth, int):
                raise SchemaError("depth : entier attendu")
            if self.depth < 0:
                raise SchemaError("depth : doit être ≥ 0")
            if self.depth == 0 and self.parent_id is not None:
                raise SchemaError("depth = 0 exige parent_id = None")
            if self.depth >= 1 and self.parent_id is None:
                raise SchemaError("depth ≥ 1 exige un parent_id")
        _set(self, "author", _opt_str(self.author, "author"))
        _set(self, "created_at", _opt_datetime(self.created_at, "created_at"))
        if self.created_at_raw is not None:
            _set(self, "created_at_raw", _str(self.created_at_raw, "created_at_raw", allow_empty=True))

    def to_dict(self) -> dict[str, Any]:
        """Dictionnaire sérialisable en JSON (dates converties en ISO 8601)."""
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Comment":
        """Construit et valide un ``Comment`` ; lève ``SchemaError`` si un champ est invalide."""
        return _from_dict(cls, data)


@dataclass(frozen=True)
class Annotation:
    """Position d'un commentaire selon un annotateur.

    ``ironie`` et ``toxique`` sont orthogonaux à la position et cumulables avec
    n'importe laquelle, y compris ``HORS_SUJET``. ``annotator`` est un
    identifiant d'annotateur (pseudonyme), jamais un nom. ``annotated_at`` sert
    aux statistiques de rythme et à garder la dernière version d'une annotation.
    """

    comment_id: str
    annotator: str
    position: Position
    ironie: bool = False
    toxique: bool = False
    annotated_at: datetime | None = None

    def __post_init__(self) -> None:
        _set(self, "comment_id", _str(self.comment_id, "comment_id"))
        _set(self, "annotator", _str(self.annotator, "annotator"))
        _set(self, "position", _enum(Position, self.position, "position"))
        _set(self, "ironie", _bool(self.ironie, "ironie"))
        _set(self, "toxique", _bool(self.toxique, "toxique"))
        _set(self, "annotated_at", _opt_datetime(self.annotated_at, "annotated_at"))

    def to_dict(self) -> dict[str, Any]:
        """Dictionnaire sérialisable en JSON."""
        return _to_dict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Annotation":
        """Construit et valide une ``Annotation`` ; lève ``SchemaError`` si un champ est invalide."""
        return _from_dict(cls, data)
