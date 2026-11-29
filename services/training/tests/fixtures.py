"""Fixtures inventées pour les tests de T1 — aucun contenu réel, aucun e-mail.

On reconstitue la disposition produite par ``services/annotation`` :

    <racine>/annotation/plan.json
    <racine>/annotation/annotations.jsonl
    <racine>/annotation/articles.jsonl
    <racine>/anonymized/<corpus>/posts.jsonl
    <racine>/anonymized/<corpus>/comments.jsonl

Les identifiants, titres, textes et annotateurs sont factices (``A1``, ``A2``).
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

SOURCE = "corpus_a"


def post(post_id: str, title: str, section_id: str | None = None,
         hierarchy: str = "nested") -> dict:
    data = {
        "post_id": post_id,
        "source": "lefaso",
        "title": title,
        "hierarchy": hierarchy,
    }
    if section_id is not None:
        data["section_id"] = section_id
        data["section_path"] = ["Actualités", f"Rubrique {section_id}"]
    return data


def comment(comment_id: str, post_id: str, text: str,
            parent_id: str | None = None, depth: int | None = None) -> dict:
    return {
        "comment_id": comment_id,
        "post_id": post_id,
        "text": text,
        "parent_id": parent_id,
        "depth": depth,
    }


def annotation(comment_id: str, annotator: str, position: str,
               ironie: bool = False, toxique: bool = False,
               annotated_at: str | None = None) -> dict:
    return {
        "comment_id": comment_id,
        "annotator": annotator,
        "position": position,
        "ironie": ironie,
        "toxique": toxique,
        "annotated_at": annotated_at,
    }


def article_note(post_id: str, unusable: bool = False, annotator: str = "A1",
                 target: str = "", noted_at: str | None = None) -> dict:
    return {
        "post_id": post_id,
        "annotator": annotator,
        "target": target,
        "unusable": unusable,
        "noted_at": noted_at,
    }


def plan_item(post_id: str, split: str, section: str | None = None,
              corpus: str = SOURCE, n_comments: int = 0) -> dict:
    return {
        "post_id": post_id,
        "split": split,
        "corpus": corpus,
        "n_comments": n_comments,
        "section": section or "?",
    }


@dataclass
class Dataset:
    """Contenu d'un petit jeu de données, prêt à être écrit sur disque."""

    posts: list[dict]
    comments: list[dict]
    plan: list[dict]
    annotations: list[dict] = field(default_factory=list)
    articles: list[dict] = field(default_factory=list)
    sources: list[str] = field(default_factory=lambda: [SOURCE])
    #: Si fourni : contenu propre à chaque dossier source (test multi-corpus).
    corpus_content: dict[str, tuple[list[dict], list[dict]]] | None = None


def default_dataset() -> Dataset:
    """7 articles (4 train dont aucun inexploitable, 3 test), 9 commentaires annotés.

    Articles train : ``lefaso:1`` (2 commentaires), ``lefaso:2`` (2, dont une
    réponse), ``lefaso:3`` (2, hiérarchie **plate**) ; test : ``lefaso:5``,
    ``lefaso:6``, ``lefaso:7``. ``lefaso:4`` est au plan mais ne sera utilisé
    que par le test « article inexploitable ».
    """
    posts = [
        post("lefaso:1", "Article fictif A", "4"),
        post("lefaso:2", "Article fictif B", "4"),
        post("lefaso:3", "Article fictif C", "5", hierarchy="flat"),
        post("lefaso:4", "Article fictif D", "6"),
        post("lefaso:5", "Article fictif E", "5"),
        post("lefaso:6", "Article fictif F", "6"),
        post("lefaso:7", "Article fictif G", "7"),
    ]
    comments = [
        comment("lefaso:1:c1", "lefaso:1", "Commentaire fictif favorable."),
        comment("lefaso:1:c2", "lefaso:1", "Commentaire fictif defavorable."),
        comment("lefaso:2:c3", "lefaso:2", "Commentaire fictif neutre."),
        comment("lefaso:2:c4", "lefaso:2", "Reponse fictive au commentaire precedent.",
                parent_id="lefaso:2:c3", depth=1),
        comment("lefaso:3:c5", "lefaso:3", "Commentaire fictif hors sujet."),
        comment("lefaso:3:c6", "lefaso:3", "Commentaire fictif encore."),
        comment("lefaso:4:c7", "lefaso:4", "Commentaire fictif d'article inexploitable."),
        comment("lefaso:5:c8", "lefaso:5", "Commentaire fictif test un."),
        comment("lefaso:6:c9", "lefaso:6", "Commentaire fictif test deux."),
        comment("lefaso:7:c10", "lefaso:7", "Commentaire fictif test trois."),
    ]
    plan = [
        plan_item("lefaso:1", "train", "4"),
        plan_item("lefaso:2", "train", "4"),
        plan_item("lefaso:3", "train", "5"),
        plan_item("lefaso:4", "train", "6"),
        plan_item("lefaso:5", "test", "5"),
        plan_item("lefaso:6", "test", "6"),
        plan_item("lefaso:7", "test", "7"),
    ]
    annotations = [
        annotation("lefaso:1:c1", "A1", "favorable"),
        annotation("lefaso:1:c2", "A1", "defavorable"),
        annotation("lefaso:2:c3", "A1", "neutre"),
        annotation("lefaso:2:c4", "A1", "favorable"),
        annotation("lefaso:3:c5", "A1", "hors_sujet"),
        annotation("lefaso:3:c6", "A1", "neutre"),
        annotation("lefaso:4:c7", "A1", "favorable"),
        annotation("lefaso:5:c8", "A1", "favorable"),
        annotation("lefaso:6:c9", "A1", "defavorable"),
        annotation("lefaso:7:c10", "A1", "neutre"),
    ]
    return Dataset(posts=posts, comments=comments, plan=plan, annotations=annotations)


def many_articles(n_articles: int = 10, per_article: int = 2,
                  train_count: int | None = None) -> Dataset:
    """``n_articles`` articles × ``per_article`` commentaires, un label par tour."""
    positions = ("favorable", "defavorable", "neutre", "hors_sujet")
    train_count = n_articles if train_count is None else train_count
    posts, comments, plan, annotations = [], [], [], []
    for i in range(1, n_articles + 1):
        post_id = f"lefaso:{i}"
        section = str(4 + i % 3)
        split = "train" if i <= train_count else "test"
        posts.append(post(post_id, f"Article fictif {i}", section))
        plan.append(plan_item(post_id, split, section))
        for j in range(1, per_article + 1):
            comment_id = f"{post_id}:c{j}"
            comments.append(comment(comment_id, post_id, f"Commentaire fictif {i}-{j}."))
            annotations.append(annotation(comment_id, "A1", positions[(i + j) % 4]))
    return Dataset(posts=posts, comments=comments, plan=plan, annotations=annotations)


def _annotation_plan_module():
    """Module ``fasopulse_annotation.plan`` s'il est importable, sinon ``None``.

    Les tests de ``training`` ne doivent **pas** dépendre du service voisin :
    on utilise son écrivain de plan quand il est disponible (même dépôt), et à
    défaut on écrit exactement le même format JSON à la main. Aucun réseau.
    """
    try:
        from fasopulse_annotation import plan as plan_module  # type: ignore[import-not-found]
        return plan_module
    except ImportError:
        pass
    src = Path(__file__).resolve().parents[2] / "annotation" / "src"
    if src.is_dir():
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        try:
            from fasopulse_annotation import plan as plan_module  # type: ignore[import-not-found]
            return plan_module
        except ImportError:  # service absent ou cassé : repli local
            return None
    return None


def write_plan_file(path: Path | str, articles: list[dict], sources: list[str]) -> None:
    """Écrit ``plan.json`` au format de ``fasopulse_annotation.plan.write_plan``.

    Si le module d'annotation est importable, on passe par lui (contrat réel) ;
    sinon on reproduit exactement sa structure : ``created_at``, ``config``,
    ``sources``, ``articles``.
    """
    path = Path(path)
    plan_module = _annotation_plan_module()
    if plan_module is not None:
        plan_module.write_plan(
            path,
            [plan_module.PlanItem(**item) for item in articles],
            plan_module.PlanConfig(),
            list(sources),
            force=True,
        )
        return
    data = {
        "created_at": "2026-10-28T00:00:00+00:00",
        "config": {},
        "sources": list(sources),
        "articles": list(articles),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def rewrite_plan_sources(annotation_dir: Path | str, sources: list[str]) -> None:
    """Réécrit ``plan.json`` avec les ``sources`` données, articles inchangés (R1)."""
    plan_path = Path(annotation_dir) / "plan.json"
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    write_plan_file(plan_path, data["articles"], sources)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_dataset(root: Path | str, dataset: Dataset) -> Path:
    """Écrit le jeu de données sous ``root`` et renvoie le dossier d'annotation."""
    root = Path(root)
    for source in dataset.sources:
        corpus = root / "anonymized" / source
        if dataset.corpus_content and source in dataset.corpus_content:
            posts, comments = dataset.corpus_content[source]
        else:
            posts, comments = dataset.posts, dataset.comments
        _write_jsonl(corpus / "posts.jsonl", posts)
        _write_jsonl(corpus / "comments.jsonl", comments)
    annotation_dir = root / "annotation"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    write_plan_file(annotation_dir / "plan.json", dataset.plan, list(dataset.sources))
    _write_jsonl(annotation_dir / "annotations.jsonl", dataset.annotations)
    if dataset.articles:
        _write_jsonl(annotation_dir / "articles.jsonl", dataset.articles)
    return annotation_dir
