"""Étape 1 — préparer les exemples d'entraînement (pur Python, sans torch).

Ce module ne dépend que de la bibliothèque standard et de ``fasopulse_common`` :
on peut donc le tester sur n'importe quelle machine, sans GPU ni réseau (T1).

Chaîne de lecture :

1. **le plan** — ``plan.json`` (écrit par ``services/annotation``) donne la liste
   des articles et leur split (``test`` gelé / ``train``) ;
2. **les corpus anonymisés** — ``data/anonymized/<corpus>/posts.jsonl`` et
   ``comments.jsonl`` donnent les titres, les textes et les fils (pour v2) ;
3. **les annotations** — ``annotations.jsonl`` est en ajout seul : *la dernière
   ligne gagne* pour un couple (commentaire, annotateur) ; avec plusieurs
   annotateurs et sans filtre, on ne garde que les commentaires où ils sont
   **d'accord** sur la position ;
4. **les notes d'article** — ``articles.jsonl`` marque les articles
   ``unusable`` (nécrologie, communiqué…) : tous leurs commentaires sont exclus.

``annotations.jsonl`` et ``articles.jsonl`` sont écrits en ajout seul : une
coupure ne peut tronquer que la dernière ligne. Ces deux fichiers sont donc lus
ligne à ligne, et une ligne illisible (JSON tronqué, objet hors schéma) est
**ignorée et comptée** (``stats["unreadable_lines"]``), comme le fait
``AnnotationStore`` ; une ligne vide est ignorée sans être comptée.

Le split ``test`` n'est **jamais** utilisé pour régler quoi que ce soit : il ne
sert qu'à ``services/evaluation``. ``load_examples`` le renvoie à part et
``split_train_val`` ne travaille que sur la liste d'entraînement.

Aucune fonction de ce module n'écrit ni n'affiche un texte de commentaire.
"""
from __future__ import annotations

import json
import random
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Mapping, Sequence, TypeVar

from fasopulse_common import (
    POSITIONS,
    Annotation,
    Comment,
    Hierarchy,
    Post,
    SchemaError,
    build_input,
    group_by_post,
    index_by_id,
    read_jsonl,
)

#: Labels de position, dans l'ordre des indices du classifieur (0..3).
#: Dérivés du schéma gelé (:data:`fasopulse_common.POSITIONS`) : impossible de
#: diverger de l'ordre canonique du schéma sans le voir dans les tests.
LABELS: tuple[str, ...] = tuple(position.value for position in POSITIONS)
LABEL_INDEX: dict[str, int] = {name: i for i, name in enumerate(LABELS)}

#: Rubrique absente : le plan d'annotation écrit ``"?"`` (``NO_SECTION`` de plan.py).
NO_SECTION = "?"

#: Versions d'entrée acceptées par :func:`fasopulse_common.build_input`.
VERSIONS = ("v1", "v2")


@dataclass(frozen=True)
class Example:
    """Un commentaire annoté, prêt pour le tokenizer.

    ``context`` est le ``ModelInput.context(sep)`` de ``fasopulse_common``
    (titre seul en v1, titre + parent en v2) ; ``target`` est le texte du
    commentaire **normalisé** par la même bibliothèque.
    """

    comment_id: str
    post_id: str
    section: str | None
    context: str
    target: str
    label: int
    ironie: bool
    toxique: bool


class ExampleSet(dict):
    """``{"train": [...], "test": [...]}`` + compteurs d'exclusion.

    Sous-classe de ``dict`` pour respecter la signature ``dict[str, list[Example]]``
    de :func:`load_examples` tout en transportant les comptes que
    :func:`describe` doit afficher (posts ``flat`` écartés en v2, articles
    inexploitables, désaccords…). Ces compteurs ne contiennent **aucun texte**.
    """

    def __init__(
        self,
        data: Mapping[str, list[Example]] | None = None,
        stats: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(data or {})
        # Référence partagée : load_examples continue d'incrémenter les compteurs
        # après la construction, describe les lit à la fin.
        self.stats: dict[str, int] = stats if stats is not None else {}


# --------------------------------------------------------------------------- #
# Étape 1 — lire le plan et retrouver les corpus
# --------------------------------------------------------------------------- #
def _read_plan(annotation_dir: Path) -> dict:
    plan_path = annotation_dir / "plan.json"
    if not plan_path.is_file():
        raise FileNotFoundError(
            f"{plan_path} : plan d'annotation attendu "
            "(python -m fasopulse_annotation plan …)"
        )
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("articles"), list):
        raise ValueError(f"{plan_path} : structure invalide (clé « articles » attendue)")
    return data


def _corpus_dir(annotation_dir: Path, source: str) -> Path:
    """Retrouve un dossier de corpus anonymisé depuis ``plan.json``.

    L'outil d'annotation écrit ``sources`` **telles que tapées** : un nom simple
    (``lefaso_20261028``) ou un chemin relatif à la racine du dépôt
    (``data/anonymized/lefaso_20261028``, avec ``/`` ou ``\\``). Résolution
    déterministe, dans cet ordre exact :

    1. chemin **absolu** (``Path.is_absolute()``) : utilisé **tel quel** — s'il
       n'existe pas, :func:`_load_corpora` lève une erreur explicite ;
    2. chemin **relatif existant depuis le dossier courant** (``Path(source)``,
       relatif au ``cwd``) — le cas normal quand on lance la commande depuis la
       racine du dépôt ;
    3. repli : ``<parent de annotation_dir>/anonymized/<nom>``, où ``<nom>`` est
       :attr:`Path.name` de la source (``data/anonymized/lefaso_20261028`` et
       ``lefaso_20261028`` mènent au même dossier). Reprendre la source entière
       fabriquerait ``data/anonymized/data/anonymized/…``.

    Le repli n'est utilisé que si la source n'est pas absolue et que la forme
    relative n'existe pas depuis le ``cwd`` ; c'est :func:`_load_corpora` qui
    lève alors une erreur explicite si même le repli est absent, sans jamais
    citer de texte de commentaire ni de nom d'auteur.
    """
    # « \\ » écrit par un plan créé sous Windows : séparateur partout (Colab/Kaggle = Linux).
    candidate = Path(source.replace("\\", "/"))
    if candidate.is_absolute():          # 1. chemin absolu
        return candidate
    if candidate.is_dir():               # 2. relatif existant depuis le cwd
        return candidate
    # 3. repli : le NOM de la source, jamais la source entière.
    return annotation_dir.parent / "anonymized" / candidate.name


def _load_corpora(
    annotation_dir: Path, sources: Sequence[str]
) -> tuple[dict[str, Post], dict[str, list[Comment]]]:
    """Charge les corpus du plan ; le **premier** dossier gagne pour un même post."""
    posts: dict[str, Post] = {}
    threads: dict[str, list[Comment]] = {}
    for source in sources:
        directory = _corpus_dir(annotation_dir, source)
        posts_file, comments_file = directory / "posts.jsonl", directory / "comments.jsonl"
        if not posts_file.is_file() or not comments_file.is_file():
            raise FileNotFoundError(f"{directory} : posts.jsonl et comments.jsonl attendus")
        by_post = group_by_post(read_jsonl(comments_file, Comment))
        for post in read_jsonl(posts_file, Post):
            if post.post_id in posts:
                continue  # corpus déjà vu : on garde le premier
            posts[post.post_id] = post
            threads[post.post_id] = by_post.get(post.post_id, [])
    return posts, threads


# --------------------------------------------------------------------------- #
# Étape 1bis — lecture JSONL tolérante aux coupures d'écriture
# --------------------------------------------------------------------------- #
T = TypeVar("T")


def _read_tolerant(path: Path, parse: Callable[[object], T]) -> tuple[list[T], int]:
    """Lit un JSONL ligne à ligne en **ignorant** les lignes illisibles.

    Les fichiers d'annotation sont écrits en ajout seul : une coupure ne peut
    tronquer que la dernière ligne. On ne lève donc jamais pour une ligne :

    - ligne **vide** (ou blancs) : ignorée silencieusement, elle n'est **pas**
      comptée comme illisible ;
    - JSON invalide : ignorée et comptée ;
    - JSON valide mais qui n'est pas un objet conforme au schéma attendu
      (``parse`` lève) : ignorée et comptée.

    Le décodage est tolérant (``errors="replace"``) : une séquence UTF-8
    tronquée en pleine écriture ne fait jamais échouer la lecture ; la ligne
    est comptée comme illisible si le JSON n'est plus valide.

    Renvoie ``(enregistrements valides, nombre de lignes illisibles)``.
    """
    records: list[T] = []
    unreadable = 0
    if not path.is_file():
        return records, 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue  # ligne vide : pas illisible, simplement rien à lire
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                unreadable += 1
                continue
            try:
                records.append(parse(data))
            except (SchemaError, TypeError, ValueError):
                unreadable += 1
    return records, unreadable


def _read_annotations(path: Path) -> tuple[list[Annotation], int]:
    """Annotations valides de ``annotations.jsonl`` + lignes illisibles (R2)."""
    return _read_tolerant(path, Annotation.from_dict)


# --------------------------------------------------------------------------- #
# Étape 2 — annotations : dernière ligne gagnante, accord multi-annotateurs
# --------------------------------------------------------------------------- #
def _group_annotations(annotations: Sequence[Annotation]) -> dict[str, list[Annotation]]:
    """Groupe par commentaire : une annotation par annotateur (la dernière), ordre du fichier."""
    by_comment: dict[str, dict[str, Annotation]] = {}
    position_in_file: dict[tuple[str, str], int] = {}
    for lineno, ann in enumerate(annotations):
        by_comment.setdefault(ann.comment_id, {})[ann.annotator] = ann
        position_in_file[(ann.comment_id, ann.annotator)] = lineno
    return {
        comment_id: sorted(per_ann.values(), key=lambda a: position_in_file[(a.comment_id, a.annotator)])
        for comment_id, per_ann in by_comment.items()
    }


def _select_annotation(
    per_comment: Sequence[Annotation], annotator: str | None
) -> Annotation | None:
    """Annotation retenue pour un commentaire, ou ``None`` (absente / désaccord).

    - ``annotator`` fourni : seules ses lignes comptent ;
    - sinon : si plusieurs annotateurs ont des positions différentes, on écarte
      le commentaire ; s'ils sont d'accord, les indicateurs ``ironie`` et
      ``toxique`` sont cumulés (OU).
    """
    if not per_comment:
        return None
    if annotator is not None:
        for ann in per_comment:
            if ann.annotator == annotator:
                return ann
        return None
    if len({ann.position for ann in per_comment}) > 1:
        return None
    winner = per_comment[-1]  # dernière ligne du fichier
    if len({ann.annotator for ann in per_comment}) > 1:
        winner = replace(
            winner,
            ironie=any(ann.ironie for ann in per_comment),
            toxique=any(ann.toxique for ann in per_comment),
        )
    return winner


def _parse_article_note(data: object) -> tuple[str, str, bool]:
    """Valide une ligne de ``articles.jsonl`` (schéma minimal de l'outil d'annotation).

    Une note doit être un objet JSON avec ``post_id`` et ``annotator`` non vides ;
    ``unusable`` est lu comme un booléen (fausseté par défaut). Tout le reste est
    ignoré, comme dans ``AnnotationStore``. Lève ``ValueError`` sinon : l'appelant
    compte alors la ligne comme illisible.
    """
    if not isinstance(data, Mapping):
        raise ValueError("objet JSON attendu")
    post_id, annotator = data.get("post_id"), data.get("annotator")
    if not isinstance(post_id, str) or not post_id.strip():
        raise ValueError("post_id attendu")
    if not isinstance(annotator, str) or not annotator.strip():
        raise ValueError("annotator attendu")
    return post_id, annotator, bool(data.get("unusable", False))


def _load_unusable_posts(path: Path) -> tuple[set[str], int]:
    """Articles marqués inexploitables (comportement conservateur).

    La dernière note gagne **par (article, annotateur)** — corriger sa propre
    note fonctionne donc — puis **un seul** ``unusable: true`` suffit pour
    exclure l'article, quel que soit l'annotateur. Un article jugé
    inexploitable par l'un n'est pas réintroduit par la note d'un autre.
    Choix figé par test.

    Les lignes illisibles (JSON tronqué par une coupure d'écriture, objet qui
    ne respecte pas le schéma) sont ignorées comme dans ``AnnotationStore`` et
    **comptées** (R2). Renvoie ``(articles inexploitables, lignes illisibles)``.
    """
    rows, unreadable = _read_tolerant(path, _parse_article_note)
    latest: dict[tuple[str, str], bool] = {}
    for post_id, annotator, flag in rows:
        latest[(post_id, annotator)] = flag
    unusable = {post_id for (post_id, _), flag in latest.items() if flag}
    return unusable, unreadable


def _section_of(post: Post, plan_section: str | None) -> str | None:
    """Rubrique la plus précise connue, sans jamais inventer de libellé."""
    if post.section_id:
        return post.section_id
    if plan_section and plan_section != NO_SECTION:
        return plan_section
    if post.section_path:
        return post.section_path[-1]
    return None


# --------------------------------------------------------------------------- #
# Étape 3 — assembler les exemples
# --------------------------------------------------------------------------- #
def load_examples(
    annotation_dir: Path,
    version: str = "v1",
    annotator: str | None = None,
    sep: str = " | ",
) -> dict[str, list[Example]]:
    """Renvoie ``{"train": [...], "test": [...]}`` à partir du plan d'annotation.

    - ``plan.json`` fixe le split **par article** (``test`` gelé, ``train``) et
      ses ``sources`` sont résolues comme décrit dans :func:`_corpus_dir`
      (absolu, relatif au cwd, puis ``<parent>/anonymized/<nom>``) ;
    - les corpus anonymisés fournissent titres, textes et fils ;
    - ``annotations.jsonl`` : dernière ligne gagnante par (commentaire, annotateur) ;
      sans ``annotator`` et avec plusieurs annotateurs, seuls les commentaires où
      ils sont d'accord sont gardés ; les lignes illisibles (coupure d'écriture,
      hors schéma) sont **ignorées et comptées** (``unreadable_lines``) ;
    - les articles ``unusable`` de ``articles.jsonl`` sont exclus : dernière note
      **par annotateur**, et **un seul** ``unusable: true`` suffit (comportement
      conservateur, voir README §8) ; seuls les articles du plan sont comptés ;
      les lignes illisibles y sont aussi ignorées et comptées ;
    - en ``v2``, un post ``flat`` (filiation perdue) est **écarté en bloc** — même
      s'il n'a aucun commentaire annoté — et compté une fois dans les statistiques
      rendues par :func:`describe` (c'est la même règle que
      :func:`fasopulse_common.build_input`, qui lève ``ValueError``).

    Le résultat est un :class:`ExampleSet` (un ``dict``) dont l'attribut
    ``stats`` porte les comptes d'exclusion. Aucun texte n'y figure.
    """
    annotation_dir = Path(annotation_dir)
    if version not in VERSIONS:
        raise ValueError(f"version : attendu {' ou '.join(VERSIONS)}, reçu {version!r}")

    plan = _read_plan(annotation_dir)
    stats = {
        "flat_posts": 0,           # v2 : posts à hiérarchie plate écartés
        "flat_comments": 0,        # v2 : commentaires annotés perdus avec eux
        "unusable_posts": 0,       # articles du plan marqués inexploitables
        "missing_posts": 0,        # articles du plan absents des corpus
        "comments_without_annotation": 0,
        "disagreements": 0,        # commentaires écartés faute d'accord
        "unreadable_lines": 0,     # lignes tronquées / hors schéma (R2), total
        "unreadable_annotations": 0,
        "unreadable_articles": 0,
    }

    # Une note d'article ne compte que si l'article est dans le plan : les notes
    # orphelines (plan refait, corpus changé…) ne gonflent pas les statistiques.
    plan_post_ids = {item.get("post_id") for item in plan["articles"] if item.get("post_id")}
    unusable_notes, stats["unreadable_articles"] = _load_unusable_posts(
        annotation_dir / "articles.jsonl"
    )
    unusable = unusable_notes & plan_post_ids
    stats["unusable_posts"] = len(unusable)

    # R2 : lecture ligne à ligne, tolérante aux coupures d'écriture (l'outil
    # d'annotation ignore déjà la dernière ligne tronquée, comme AnnotationStore).
    annotations_lines, stats["unreadable_annotations"] = _read_annotations(
        annotation_dir / "annotations.jsonl"
    )
    stats["unreadable_lines"] = (
        stats["unreadable_annotations"] + stats["unreadable_articles"]
    )
    annotations = _group_annotations(annotations_lines)

    posts, threads = _load_corpora(annotation_dir, plan.get("sources", ()))
    out = ExampleSet({"train": [], "test": []}, stats=stats)

    for item in plan["articles"]:
        post_id = item.get("post_id")
        split = item.get("split")
        if split not in ("train", "test"):
            raise ValueError(f"plan.json : split inconnu {split!r} pour {post_id!r}")
        if not post_id or post_id in unusable:
            continue
        post = posts.get(post_id)
        if post is None:
            stats["missing_posts"] += 1
            continue

        thread = threads.get(post_id, [])
        section = _section_of(post, item.get("section"))

        # Étape 3a — sélection des annotations du fil (dernière ligne / accord).
        selected: list[tuple[Comment, Annotation]] = []
        for comment in thread:
            per_comment = annotations.get(comment.comment_id, ())
            annotation = _select_annotation(per_comment, annotator)
            if annotation is None:
                if not per_comment:
                    stats["comments_without_annotation"] += 1
                elif len({ann.position for ann in per_comment}) > 1:
                    stats["disagreements"] += 1
                continue
            selected.append((comment, annotation))

        # Étape 3b — v2 : un post plat est écarté EN BLOC, une fois par post,
        # qu'il ait ou non des commentaires annotés (même règle que build_input).
        if version == "v2" and post.hierarchy is Hierarchy.FLAT:
            stats["flat_posts"] += 1
            stats["flat_comments"] += len(selected)
            continue

        # Étape 3c — construire les exemples (contexte + cible normalisés).
        index = index_by_id(thread) if version == "v2" else None
        for comment, annotation in selected:
            model_input = build_input(post, comment, version, index)
            out[split].append(
                Example(
                    comment_id=comment.comment_id,
                    post_id=post_id,
                    section=section,
                    context=model_input.context(sep),
                    target=model_input.target,
                    label=LABEL_INDEX[annotation.position.value],
                    ironie=annotation.ironie,
                    toxique=annotation.toxique,
                )
            )
    return out


# --------------------------------------------------------------------------- #
# Étape 4 — découpages (toujours PAR ARTICLE, jamais par commentaire)
# --------------------------------------------------------------------------- #
def _shuffled_articles(examples: Sequence[Example], seed: int) -> list[str]:
    """Identifiants d'articles triés puis mélangés : reproductible quelle que soit l'entrée."""
    articles = sorted({example.post_id for example in examples})
    random.Random(seed).shuffle(articles)
    return articles


def split_train_val(
    train: list[Example], val_ratio: float = 0.1, seed: int = 2026
) -> tuple[list[Example], list[Example]]:
    """Découpe la liste d'entraînement en (train, val) **par article**.

    ``val_ratio`` s'applique au nombre d'articles ; au moins un article part en
    validation (si le corpus en contient au moins deux) et au moins un reste en
    entraînement. Aucun article n'est des deux côtés, et l'ordre d'entrée est
    conservé dans chaque liste.
    """
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio : attendu dans [0, 1[")
    articles = sorted({example.post_id for example in train})
    if val_ratio == 0.0 or len(articles) < 2:
        return list(train), []

    shuffled = _shuffled_articles(train, seed)
    n_val = max(1, round(len(shuffled) * val_ratio))
    n_val = min(n_val, len(shuffled) - 1)  # garder au moins un article pour l'entraînement
    val_articles = set(shuffled[:n_val])
    return (
        [example for example in train if example.post_id not in val_articles],
        [example for example in train if example.post_id in val_articles],
    )


def subsample_articles(
    examples: list[Example], fraction: float, seed: int = 2026
) -> list[Example]:
    """Pour la courbe d'apprentissage : garde ``fraction`` des **articles**.

    Tous les commentaires des articles retenus sont conservés (pas d'article
    partiel) ; au moins un article est gardé. Reproductible à graine égale.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction : attendu dans ]0, 1]")
    if fraction >= 1.0 or not examples:
        return list(examples)

    shuffled = _shuffled_articles(examples, seed)
    n_keep = max(1, round(len(shuffled) * fraction))
    kept = set(shuffled[:n_keep])
    return [example for example in examples if example.post_id in kept]


# --------------------------------------------------------------------------- #
# Étape 5 — poids de classes et statistiques agrégées
# --------------------------------------------------------------------------- #
def class_weights(examples: list[Example]) -> list[float]:
    """Poids inverses de la fréquence, de moyenne 1 sur les exemples.

    ``w_c = N / (K × n_c)`` où ``N`` est le nombre d'exemples, ``K`` le nombre
    de classes **présentes** et ``n_c`` l'effectif de la classe ``c``. Une
    classe absente reçoit ``0.0`` (elle ne peut pas être prédite avec ce jeu).
    """
    counts = Counter(example.label for example in examples)
    total = len(examples)
    weights = [0.0] * len(LABELS)
    if not counts:
        return weights
    k = len(counts)
    for label, n in counts.items():
        if 0 <= label < len(weights) and n:
            weights[label] = total / (k * n)
    return weights


def describe(examples: dict[str, list[Example]]) -> dict:
    """Comptes par split, par label et par rubrique — **aucun texte**.

    Retourne ::

        {"counts": {"train": n, "test": n},
         "articles": {"train": a, "test": a},
         "by_label": {"train": {label: n, …}, "test": {…}},
         "by_section": {"train": {rubrique: n, …}, "test": {…}},
         "excluded": {…}}          # seulement si load_examples a fourni ses stats

    Les clés de ``by_label`` suivent l'ordre de :data:`LABELS` (toutes
    présentes, même à zéro). Une rubrique inconnue est comptée sous ``"?"``.
    """
    out: dict = {"counts": {}, "articles": {}, "by_label": {}, "by_section": {}}
    for split in ("train", "test"):
        items = examples.get(split, [])
        out["counts"][split] = len(items)
        out["articles"][split] = len({example.post_id for example in items})
        label_counts = Counter(example.label for example in items)
        out["by_label"][split] = {
            name: label_counts.get(index, 0) for index, name in enumerate(LABELS)
        }
        section_counts = Counter(example.section or NO_SECTION for example in items)
        out["by_section"][split] = dict(sorted(section_counts.items()))

    stats = getattr(examples, "stats", None)
    if stats:
        out["excluded"] = dict(stats)
    return out
