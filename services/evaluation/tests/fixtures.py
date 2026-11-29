"""Fixtures inventées pour les tests de T4 — aucun contenu réel, aucun e-mail.

Deux familles :

1. un petit jeu de données au format ``services/annotation`` (plan + corpus
   anonymisés + annotations) pour ``run`` et la CLI, avec un split test de
   2 articles ; les labels du test et les sorties de ``FakePredictor`` sont
   calculés à la main (voir ``test_run_cli.py``) ;
2. des annotations inter-annotateurs (``A1``, ``A2``, ``A1-bis``) pour
   ``agreement``.

Les identifiants, titres et textes sont factices (``lefaso:NN``, « Titre
fictif … », « Bravo … ») ; les mots déclencheurs sont ceux de
``FakePredictor`` (documentation de ``services/inference-api``).
"""
from __future__ import annotations

import json
from pathlib import Path

SOURCE = "corpus_eval"


def post(post_id: str, title: str) -> dict:
    return {
        "post_id": post_id,
        "source": "lefaso",
        "title": title,
        "hierarchy": "nested",
        "section_id": "4",
        "section_path": ["Actualités", "Rubrique 4"],
    }


def comment(comment_id: str, post_id: str, text: str) -> dict:
    return {"comment_id": comment_id, "post_id": post_id, "text": text}


def annotation(comment_id: str, annotator: str, position: str,
               ironie: bool = False, toxique: bool = False) -> dict:
    return {
        "comment_id": comment_id,
        "annotator": annotator,
        "position": position,
        "ironie": ironie,
        "toxique": toxique,
        "annotated_at": None,
    }


def plan_item(post_id: str, split: str) -> dict:
    return {"post_id": post_id, "split": split, "corpus": SOURCE,
            "n_comments": 0, "section": "4"}


def eval_dataset() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """(posts, comments, plan, annotations) du jeu d'évaluation.

    Split test : ``lefaso:5`` (2 commentaires) et ``lefaso:6`` (2).
    Split train : ``lefaso:1`` (1 commentaire) — sert à régler les baselines.
    Drapeaux : ``lefaso:6:c1`` toxique, ``lefaso:6:c2`` ironie.
    """
    posts = [
        post("lefaso:1", "Titre fictif A"),
        post("lefaso:5", "Titre fictif E"),
        post("lefaso:6", "Titre fictif F"),
    ]
    comments = [
        comment("lefaso:1:c1", "lefaso:1", "Bravo."),
        comment("lefaso:5:c1", "lefaso:5", "Bravo."),
        comment("lefaso:5:c2", "lefaso:5", "Jamais."),
        comment("lefaso:6:c1", "lefaso:6", "Insulte contre."),
        comment("lefaso:6:c2", "lefaso:6", "Ironique publicité."),
    ]
    plan = [
        plan_item("lefaso:1", "train"),
        plan_item("lefaso:5", "test"),
        plan_item("lefaso:6", "test"),
    ]
    annotations = [
        annotation("lefaso:1:c1", "A1", "favorable"),
        annotation("lefaso:5:c1", "A1", "favorable"),
        annotation("lefaso:5:c2", "A1", "neutre"),
        annotation("lefaso:6:c1", "A1", "defavorable", toxique=True),
        annotation("lefaso:6:c2", "A1", "favorable", ironie=True),
    ]
    return posts, comments, plan, annotations


def accord_dataset() -> list[dict]:
    """Annotations inter-annotateurs (kappa calculés à la main, cf. tests).

    Position : ``favorable, defavorable, neutre, hors_sujet``.
    - A1 / A2 : 4 commentaires partagés, kappa = 7/11 ;
    - A1-bis (réannotation de A1) : 3 commentaires partagés avec A1, kappa = 1.
    """
    lignes = [
        annotation("art:x:c1", "A1", "favorable"),
        annotation("art:x:c2", "A1", "favorable"),
        annotation("art:x:c3", "A1", "neutre"),
        annotation("art:x:c4", "A1", "defavorable"),
        annotation("art:x:c5", "A1", "favorable"),
        annotation("art:x:c1", "A2", "favorable"),
        annotation("art:x:c2", "A2", "neutre"),
        annotation("art:x:c3", "A2", "neutre"),
        annotation("art:x:c4", "A2", "defavorable"),
        annotation("art:x:c1", "A1-bis", "favorable"),
        annotation("art:x:c2", "A1-bis", "favorable"),
        annotation("art:x:c3", "A1-bis", "neutre"),
    ]
    return lignes


def write_accord(annotation_dir: Path, lignes: list[dict] | None = None,
                 extra_plain: str = "") -> Path:
    """Écrit ``annotation_dir/annotations.jsonl`` (+ lignes brutes volontairement tronquées)."""
    annotation_dir.mkdir(parents=True, exist_ok=True)
    lignes = accord_dataset() if lignes is None else lignes
    contours = [json.dumps(ligne, ensure_ascii=False) for ligne in lignes]
    texte = "\n".join(contours) + "\n" + extra_plain
    (annotation_dir / "annotations.jsonl").write_text(texte, encoding="utf-8")
    return annotation_dir


def eval_dataset_train_deux_labels() -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """Jeu d'évaluation dont le **train porte deux labels** (renfort R1 de T12).

    Le jeu de :func:`eval_dataset` n'a qu'**un** label dans le train : la
    référence ``prior`` y coïncide avec ``majority`` (une implémentation
    « one-hot majoritaire » passerait donc inaperçue). Ici :

    - train : ``lefaso:1`` (2 favorables) et ``lefaso:2`` (1 favorable,
      1 neutre) → 4 commentaires, proportions (0,75 / 0 / 0,25 / 0) ;
    - test : ``lefaso:5`` (1 favorable, 1 neutre) — un seul article.

    Prédiction ``prior`` : (75 / 0 / 25 / 0) pour **chaque** commentaire.
    En PCC, l'article est donc prédit (75 / 0 / 25 / 0) contre une référence
    (50 / 0 / 50 / 0) → MAE 12,5, max 25. En CC (position la plus probable du
    train, « favorable »), il est prédit 100 % favorable → MAE 25, max 50 :
    une implémentation one-hot donnerait 25 / 50 en PCC et serait détectée.

    Ces fixtures sont **nouvelles** : celles de T4 (``eval_dataset``) ne sont
    pas modifiées (train d'un seul commentaire).
    """
    posts = [
        post("lefaso:1", "Titre fictif A"),
        post("lefaso:2", "Titre fictif B"),
        post("lefaso:5", "Titre fictif E"),
    ]
    comments = [
        comment("lefaso:1:c1", "lefaso:1", "Bravo."),
        comment("lefaso:1:c2", "lefaso:1", "Bravo encore."),
        comment("lefaso:2:c1", "lefaso:2", "Bravo toujours."),
        comment("lefaso:2:c2", "lefaso:2", "Avis partagé."),
        comment("lefaso:5:c1", "lefaso:5", "Bravo."),
        comment("lefaso:5:c2", "lefaso:5", "Avis partagé."),
    ]
    plan = [
        plan_item("lefaso:1", "train"),
        plan_item("lefaso:2", "train"),
        plan_item("lefaso:5", "test"),
    ]
    annotations = [
        annotation("lefaso:1:c1", "A1", "favorable"),
        annotation("lefaso:1:c2", "A1", "favorable"),
        annotation("lefaso:2:c1", "A1", "favorable"),
        annotation("lefaso:2:c2", "A1", "neutre"),
        annotation("lefaso:5:c1", "A1", "favorable"),
        annotation("lefaso:5:c2", "A1", "neutre"),
    ]
    return posts, comments, plan, annotations


def _write_dataset(
    root: Path,
    jeu: tuple[list[dict], list[dict], list[dict], list[dict]],
) -> Path:
    """Écrit un jeu ``(posts, comments, plan, annotations)`` sous ``root``.

    Renvoie le dossier d'annotation (format ``services/annotation`` : plan,
    corpus anonymisé, annotations). Aucune donnée réelle.
    """
    posts, comments, plan, annotations = jeu
    corpus = root / "anonymized" / SOURCE
    corpus.mkdir(parents=True, exist_ok=True)
    (corpus / "posts.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in posts) + "\n", encoding="utf-8")
    (corpus / "comments.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in comments) + "\n", encoding="utf-8")
    annotation_dir = root / "annotation"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    plan_data = {"created_at": "2026-11-02T00:00:00+00:00", "config": {},
                 "sources": [SOURCE], "articles": plan}
    (annotation_dir / "plan.json").write_text(
        json.dumps(plan_data, ensure_ascii=False, indent=1), encoding="utf-8")
    (annotation_dir / "annotations.jsonl").write_text(
        "\n".join(json.dumps(a, ensure_ascii=False) for a in annotations) + "\n",
        encoding="utf-8")
    return annotation_dir


def write_eval_dataset(root: Path) -> Path:
    """Écrit le jeu d'évaluation sous ``root`` ; renvoie le dossier d'annotation."""
    return _write_dataset(root, eval_dataset())


def write_eval_dataset_train_deux_labels(root: Path) -> Path:
    """Écrit le jeu à train de **deux labels** (renfort R1) ; renvoie le dossier d'annotation."""
    return _write_dataset(root, eval_dataset_train_deux_labels())


def exemple_simple(label: int, post_id: str = "p", comment_id: str = "c"):
    """Exemple au duck-typing de ``Example`` (aucun import de torch requis)."""
    from types import SimpleNamespace

    return SimpleNamespace(
        comment_id=comment_id, post_id=post_id, section=None,
        context="contexte fictif", target="cible fictive",
        label=label, ironie=False, toxique=False,
    )
