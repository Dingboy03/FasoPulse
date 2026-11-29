"""Export minimal pour entraîner sur un GPU en ligne (Kaggle) — décision du 2026-11-06.

**Ce qui part** : uniquement le split **entraînement**, réduit au strict nécessaire :
titre et rubrique de l'article, texte des commentaires (déjà anonymisés :
``[PSEUDO]``, ``[EMAIL]``…), fils de réponses, labels.

**Ce qui ne part jamais** : le split **test** (il reste sur le PC, l'évaluation
se fait en local) ; les auteurs, même pseudonymisés ; les dates ; le texte des
articles ; les URL ; les identifiants lefaso (remplacés par ``p0001``,
``p0001:c0001``… sans table de correspondance dans le paquet) ; la « cible »
écrite pour chaque article.

Un audit relit le paquet avant de l'écrire : identifiant lefaso, auteur, date,
e-mail, téléphone, article du test → refus, rien n'est produit. Les motifs
e-mail/téléphone viennent de :mod:`fasopulse_common.pii` (une seule source pour
tout le dépôt, correctif T11 du 2026-11-13) : l'export reconnaît donc exactement
les mêmes formats que l'anonymiseur, y compris les numéros ``0X …``.

Robustesse (même correctif) : ``articles.jsonl`` est lu par
:func:`fasopulse_training.data._load_unusable_posts` (lignes tronquées ou hors
schéma ignorées **et comptées**, jamais un plantage) ; un élément de plan sans
``post_id`` est ignoré et compté ; une réponse dont le parent n'est pas dans le
fil exporté repasse à la racine (``parent_id=None``, ``depth=0``) ; un paquet
sans aucune annotation d'entraînement est refusé. L'écriture du zip est
**atomique** (``<out>.tmp`` puis :func:`os.replace`) : jamais de zip partiel.

Le paquet contient aussi le code nécessaire (``libs/common`` et
``services/training``) et un mode d'emploi ``KAGGLE.md``.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

from fasopulse_common import Annotation, Comment, Post, ThreadError, compute_depths, validate_thread, write_jsonl
from fasopulse_common.pii import count_contacts

from .data import _load_corpora, _load_unusable_posts, _read_annotations

BUNDLE = "fasopulse_kaggle"
CORPUS = "train"


class ExportError(ValueError):
    """Le paquet contiendrait quelque chose qui ne doit pas sortir : rien n'est écrit."""


def _minimal_corpus(annotation_dir: Path):
    """Sélectionne le strict nécessaire à l'entraînement + les comptes du rapport.

    Renvoie ``(plan, posts, commentaires, annotations, notes, test_ids,
    anciens_ids_exportes, comptes)``. ``comptes`` ne contient que des nombres
    (lignes illisibles, parents absents, éléments de plan ignorés) : aucun
    texte, aucun identifiant d'origine.
    """
    # Étape 1 — le plan : éléments inexploitables écartés et comptés (T11 §4.3.4).
    # Un élément de plan sans ``post_id`` (plan refait, entrée abîmée) ne doit
    # jamais faire échouer l'export : ``load_examples`` les ignore déjà.
    plan = json.loads((annotation_dir / "plan.json").read_text(encoding="utf-8"))
    items = [item for item in plan["articles"] if isinstance(item, Mapping)]
    plan_sans_post_id = sum(
        1 for item in plan["articles"]
        if not isinstance(item, Mapping) or not item.get("post_id")
    )
    train_items = [a for a in items if a.get("post_id") and a.get("split") == "train"]
    test_ids = {a["post_id"] for a in items if a.get("post_id") and a.get("split") == "test"}
    posts, threads = _load_corpora(annotation_dir, plan.get("sources", ()))

    # Étape 2 — articles jugés inexploitables : lecture PARTAGÉE avec T1
    # (``data._load_unusable_posts``). Elle tolère les coupures d'écriture et les
    # lignes JSON valides qui ne sont pas un objet (``null``, ``[]``) : ignorées
    # et comptées, comme le fait ``AnnotationStore`` (T11 §4.3.2).
    unusable, unreadable_articles = _load_unusable_posts(annotation_dir / "articles.jsonl")
    train_items = [a for a in train_items if a["post_id"] not in unusable]

    # Étape 3 — identifiants neutres et fils, parent absent remis à la racine.
    pid_map: dict[str, str] = {}
    cid_map: dict[str, str] = {}
    new_posts, new_comments, plan_items = [], [], []
    parents_absents = 0
    for i, item in enumerate(train_items, start=1):
        old = item["post_id"]
        if old not in posts:
            continue
        new = f"p{i:04d}"
        pid_map[old] = new
        thread = threads.get(old, [])
        # Table du fil courant seulement : un parent d'un autre article exporté
        # ne peut pas devenir parent ici (la filiation resterait incohérente).
        fil_ids = {c.comment_id for c in thread}
        for j, c in enumerate(thread, start=1):
            cid_map[c.comment_id] = f"{new}:c{j:04d}"
        p = posts[old]
        new_post = Post(post_id=new, source=p.source, title=p.title, hierarchy=p.hierarchy,
                        section_id=p.section_id, section_path=p.section_path)
        new_posts.append(new_post)
        fil: list[Comment] = []
        for c in thread:
            parent = c.parent_id
            if not parent:
                new_parent, new_depth = None, c.depth
            elif parent in fil_ids:
                new_parent, new_depth = cid_map[parent], c.depth
            else:
                # Parent hors du fil exporté : réponse traitée comme une racine
                # (``depth=0``), sinon le schéma refuserait ``depth >= 1`` sans
                # parent. Compté pour que le rapport reste honnête (T11 §4.3.3).
                new_parent, new_depth = None, 0
                parents_absents += 1
            fil.append(Comment(comment_id=cid_map[c.comment_id], post_id=new, text=c.text,
                               parent_id=new_parent, depth=new_depth))
        # Une réponse remise à la racine décale ses propres réponses : les
        # profondeurs sont recalculées depuis les parents (fil imbriqué
        # seulement ; un fil plat garde ``depth=None``), puis le fil est validé
        # selon le contrat de ``libs/common`` (correctif Claude, relecture T11).
        if any(c.depth is not None for c in fil):
            fil = compute_depths(fil)
        try:
            validate_thread(new_post, fil)
        except ThreadError as exc:
            raise ExportError(f"fil incohérent dans l'article exporté {new} : {exc}") from exc
        new_comments.extend(fil)
        plan_items.append({"post_id": new, "split": "train", "corpus": CORPUS,
                           "n_comments": len(thread), "section": item.get("section")})

    # Étape 4 — annotations : dernière version seulement (l'historique des
    # corrections ne part pas) ; lignes illisibles ignorées et comptées (T1).
    anns, unreadable_annotations = _read_annotations(annotation_dir / "annotations.jsonl")
    last: dict[tuple[str, str], Annotation] = {}
    for a in anns:
        if a.comment_id in cid_map:
            last[(a.comment_id, a.annotator)] = a
    new_anns = [Annotation(cid_map[a.comment_id], a.annotator, a.position, a.ironie, a.toxique)
                for a in last.values()]
    if not new_anns:
        # Un paquet sans une seule annotation d'entraînement n'apprend rien :
        # refus explicite AVANT toute écriture (T11 §4.3.5).
        raise ExportError("aucune annotation d'entraînement")

    notes: list[dict] = []  # les articles inexploitables ne sont pas exportés : aucune note utile à transmettre
    new_plan = {"created_at": datetime.now(timezone.utc).isoformat(), "config": {},
                "sources": [f"anonymized/{CORPUS}"], "articles": plan_items,
                "export": {"kind": "kaggle-train-only", "date": datetime.now(timezone.utc).date().isoformat()}}
    comptes = {
        "lignes_illisibles_annotations": unreadable_annotations,
        "lignes_illisibles_articles": unreadable_articles,
        "parents_absents": parents_absents,
        "plan_sans_post_id": plan_sans_post_id,
    }
    return new_plan, new_posts, new_comments, new_anns, notes, test_ids, set(pid_map), comptes


def audit_bundle(plan: dict, posts, comments, anns, test_ids: set[str], exported_old_ids: set[str]) -> dict:
    """Vérifie le contenu ; lève ``ExportError`` au moindre problème. Ne renvoie que des comptes."""
    problems = []
    if exported_old_ids & test_ids:
        problems.append("article du test présent")
    if any(a["split"] != "train" for a in plan["articles"]):
        problems.append("split autre que train dans le plan")
    ids = [p.post_id for p in posts] + [c.comment_id for c in comments] + [a.comment_id for a in anns]
    if any("lefaso" in i or "facebook" in i for i in ids):
        problems.append("identifiant d'origine présent")
    if any(c.author is not None or c.created_at is not None or c.created_at_raw is not None for c in comments):
        problems.append("auteur ou date présent")
    if any(p.text or p.url or p.published_at or p.collected_at for p in posts):
        problems.append("texte, URL ou date d'article présent")
    if any(a.annotated_at is not None for a in anns):
        problems.append("date d'annotation présente")
    texts = [c.text for c in comments] + [p.title for p in posts]
    # Motifs partagés avec l'anonymiseur (libs/common/pii) : mêmes formats
    # reconnus, y compris les numéros « 0X … » (T11 §4.3.1).
    contacts = [count_contacts(t) for t in texts]
    emails = sum(c["emails"] for c in contacts)
    phones = sum(c["phones"] for c in contacts)
    if emails or phones:
        problems.append(f"{emails} e-mail(s) et {phones} téléphone(s) détectés")
    known = {c.comment_id for c in comments}
    if any(a.comment_id not in known for a in anns):
        problems.append("annotation sans commentaire")
    if problems:
        raise ExportError("export refusé : " + " ; ".join(problems))
    return {"articles": len(posts), "commentaires": len(comments), "annotations": len(anns)}


KAGGLE_MD = """# Entraîner FasoPulse sur un GPU Kaggle

Ce paquet ne contient que l'**entraînement** anonymisé et réduit (aucun auteur, date, URL,
texte d'article ni identifiant d'origine ; **aucun article du test**). Le test reste sur ton PC.

## 1. Une seule fois
- Compte Kaggle **vérifié par téléphone** (nécessaire pour le GPU et Internet).

## 2. Envoyer le paquet
- Kaggle → *Datasets* → *New Dataset* → glisser `fasopulse_kaggle.zip` → visibilité **Private** → *Create*.

## 3. Le notebook
- *Code* → *New Notebook* → *Add Input* : ton dataset.
- *Settings* : **Accelerator = GPU T4 x2** (ou P100), **Internet = On** (téléchargement de `camembert-base`).
- Cellules, dans l'ordre :

```python
import glob, shutil
src = glob.glob("/kaggle/input/**/fasopulse_kaggle", recursive=True)[0]
shutil.copytree(src, "/kaggle/working/fp", dirs_exist_ok=True)
```
```python
!pip install -q /kaggle/working/fp/code/libs/common /kaggle/working/fp/code/services/training
!cd /kaggle/working/fp && python -m fasopulse_training describe --annotation-dir data/annotation
```
```python
!cd /kaggle/working/fp && python -m fasopulse_training train --annotation-dir data/annotation \\
    --base-model camembert-base --device cuda --fp16 --max-length 256 --out-dir /kaggle/working/models
```
```python
!cd /kaggle/working && zip -qr models.zip models && ls -lh models.zip
```

## 4. Récupérer le modèle
- Panneau de droite → *Output* → `models.zip` → télécharger.
- Sur ton PC : dézipper dans `FasoPulse/` (on obtient `models/<run_id>/`), puis :
  `python -m fasopulse_evaluation run --model models/<run_id>`

## 5. Après
- Supprimer le dataset et la sortie du notebook sur Kaggle quand tu n'en as plus besoin.
"""


def _copy_code(repo_root: Path, dest: Path) -> None:
    for rel in ("libs/common", "services/training"):
        src = repo_root / rel
        for name in ("pyproject.toml", "README.md"):
            if (src / name).exists():
                (dest / rel).mkdir(parents=True, exist_ok=True)
                shutil.copy2(src / name, dest / rel / name)
        shutil.copytree(src / "src", dest / rel / "src", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "*.pyc"))


def _ecrire_zip_atomique(bundle_dir: Path, out_zip: Path) -> None:
    """Écrit le paquet dans ``<out>.tmp`` puis le renomme d'un coup (``os.replace``).

    ``os.replace`` est atomique sur le même système de fichiers : un lecteur
    voit soit l'ancien paquet, soit le nouveau, jamais un zip à moitié écrit.
    En cas d'erreur, le ``.tmp`` est supprimé ; si aucun fichier n'existait
    déjà à l'emplacement final, il n'en reste **aucun** (T11 §4.3.6). Un paquet
    d'une export précédente n'est pas détruit par une tentative ratée : il
    reste l'ancien paquet complet, jamais un zip partiel.
    """
    tmp_zip = out_zip.with_name(out_zip.name + ".tmp")
    deja_present = out_zip.exists()
    try:
        with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(bundle_dir.rglob("*")):
                if f.is_file():
                    zf.write(f, f.relative_to(bundle_dir.parent).as_posix())
        os.replace(tmp_zip, out_zip)
    except BaseException:
        tmp_zip.unlink(missing_ok=True)
        if not deja_present:
            out_zip.unlink(missing_ok=True)
        raise


def export_kaggle(annotation_dir: Path | str, out_zip: Path | str, repo_root: Path | str = ".") -> dict:
    """Construit un paquet minimal (entraînement seul) pour Kaggle et l'audite.

    Aucun auteur, date, URL ni commentaire du test gelé ; l'audit fait échouer
    l'export à la moindre coordonnée détectée. Renvoie le rapport agrégé.
    """
    annotation_dir, out_zip, repo_root = Path(annotation_dir), Path(out_zip), Path(repo_root)
    plan, posts, comments, anns, notes, test_ids, exported, comptes = _minimal_corpus(annotation_dir)
    report = audit_bundle(plan, posts, comments, anns, test_ids, exported)
    report["lignes_illisibles_ignorees"] = (
        comptes["lignes_illisibles_annotations"] + comptes["lignes_illisibles_articles"]
    )
    report.update(comptes)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / BUNDLE
        ann_dir = root / "data" / "annotation"
        ann_dir.mkdir(parents=True)
        (ann_dir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        write_jsonl(ann_dir / "annotations.jsonl", anns)
        with (ann_dir / "articles.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
            for n in notes:
                fh.write(json.dumps(n, ensure_ascii=False) + "\n")
        write_jsonl(root / "data" / "anonymized" / CORPUS / "posts.jsonl", posts)
        write_jsonl(root / "data" / "anonymized" / CORPUS / "comments.jsonl", comments)
        _copy_code(repo_root, root / "code")
        (root / "KAGGLE.md").write_text(KAGGLE_MD, encoding="utf-8")
        out_zip.parent.mkdir(parents=True, exist_ok=True)
        _ecrire_zip_atomique(root, out_zip)
    report["fichier"] = str(out_zip)
    return report
