"""Étape 2 — enregistrer les annotations sans jamais rien perdre.

Deux fichiers JSONL dans ``data/annotation/``, en **ajout seul** :

- ``annotations.jsonl`` : une ligne ``Annotation`` par validation (touche Entrée) ;
- ``articles.jsonl`` : une ligne par mise à jour de la note d'article (cible, inexploitable).

Corriger une annotation = ajouter une nouvelle ligne ; à la lecture, **la
dernière ligne gagne** pour un couple (commentaire, annotateur). Avantages :
une coupure ne peut corrompre que la dernière ligne (ignorée si illisible),
l'historique complet reste disponible, et reprendre = relire le fichier.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from fasopulse_common import Annotation, SchemaError


@dataclass(frozen=True)
class ArticleNote:
    """Note d'article : cible de la position et drapeau « inexploitable »."""
    post_id: str
    annotator: str
    target: str = ""          # « cible » : ce que Favorable / Défavorable signifient pour cet article
    unusable: bool = False    # article inexploitable (communiqué, nécrologie…) : ses commentaires sont sautés
    noted_at: str | None = None

    def to_dict(self) -> dict:
        """Dictionnaire sérialisable en JSON."""
        return {"post_id": self.post_id, "annotator": self.annotator, "target": self.target,
                "unusable": self.unusable, "noted_at": self.noted_at}


def _now() -> datetime:
    return datetime.now(timezone.utc)


class AnnotationStore:
    """Stockage en ajout seul des annotations d'un annotateur.

    ``annotations.jsonl`` et ``articles.jsonl`` ne sont jamais réécrits : la
    dernière ligne d'un commentaire l'emporte, une coupure ne perd rien.
    """
    def __init__(self, directory: Path | str, annotator: str) -> None:
        self.dir = Path(directory)
        self.annotator = annotator
        self.ann_path = self.dir / "annotations.jsonl"
        self.note_path = self.dir / "articles.jsonl"
        self.annotations: dict[str, Annotation] = {}  # comment_id → dernière annotation de cet annotateur
        self.history: list[Annotation] = []           # toutes les lignes de cet annotateur (statistiques)
        self.notes: dict[str, ArticleNote] = {}
        self.skipped_lines = 0
        self._load()

    # ------------------------------------------------------------------ lecture
    def _lines(self, path: Path):
        if not path.exists():
            return
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                self.skipped_lines += 1  # ligne tronquée par une coupure : ignorée

    def _load(self) -> None:
        for data in self._lines(self.ann_path):
            try:
                ann = Annotation.from_dict(data)
            except SchemaError:
                self.skipped_lines += 1
                continue
            if ann.annotator == self.annotator:
                self.annotations[ann.comment_id] = ann
                self.history.append(ann)
        for data in self._lines(self.note_path):
            if data.get("annotator") == self.annotator and data.get("post_id"):
                self.notes[data["post_id"]] = ArticleNote(**{k: data.get(k) for k in
                                                            ("post_id", "annotator", "target", "unusable", "noted_at")
                                                            if k in data})

    # ---------------------------------------------------------------- écriture
    def _append(self, path: Path, record: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

    def annotate(self, comment_id: str, position: str, ironie: bool = False, toxique: bool = False) -> Annotation:
        """Ajoute (ou remplace) l'annotation d'un commentaire et la renvoie."""
        ann = Annotation(comment_id, self.annotator, position, ironie, toxique, annotated_at=_now())
        self._append(self.ann_path, ann.to_dict())
        self.annotations[comment_id] = ann
        self.history.append(ann)
        return ann

    def note(self, post_id: str, target: str = "", unusable: bool = False) -> ArticleNote:
        """Ajoute (ou remplace) la note d'un article ; cible tronquée à 300 caractères."""
        note = ArticleNote(post_id, self.annotator, " ".join(str(target).split())[:300], bool(unusable),
                           _now().isoformat())
        self._append(self.note_path, note.to_dict())
        self.notes[post_id] = note
        return note
