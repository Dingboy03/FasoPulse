"""Étape 3 — décider **quoi** annoter, et dans quel ordre.

On annote des **articles entiers** (DECISIONS §6), pas des commentaires isolés :
la distribution d'opinion se mesure par article.

1. **Test (gelé)** — d'abord, à l'aveugle : ``n_test`` articles denses
   (≥ ``test_min_comments`` commentaires), les plus récents d'abord, au plus
   ``max_per_section`` par rubrique pour la diversité ; on s'arrête quand on
   atteint ``test_comments`` commentaires. Les articles à fils connus
   (``nested``) passent devant à date égale : ils servent aussi à évaluer v2.
2. **Entraînement** — ensuite : articles restants ayant entre ``train_min_comments``
   et ``train_max_comments`` commentaires, tirés **par rubrique à tour de rôle**
   (graine fixe → reproductible) jusqu'à ``train_comments`` commentaires. Aucun
   article du test n'y figure (pas de fuite). Pourquoi ces bornes : chaque article
   demande de lire le texte et d'écrire sa cible ; avec des articles de 1 à 3
   commentaires (médiane du corpus), ce temps de lecture double le coût de
   l'annotation. Le plafond évite qu'un seul article géant absorbe le budget.

Le plan est écrit une fois dans ``data/annotation/plan.json`` puis **gelé** :
le relancer n'écrase pas un plan existant (sauf ``--force``), pour que le test
reste le même du début à la fin du projet.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

from fasopulse_common import Hierarchy

from .corpus import Corpus

NO_SECTION = "?"


@dataclass(frozen=True)
class PlanItem:
    """Un article du plan : split (``test``/``train``), corpus d'origine, taille, rubrique."""
    post_id: str
    split: str          # "test" ou "train"
    corpus: str
    n_comments: int
    section: str


@dataclass
class PlanConfig:
    """Paramètres du tirage test/entraînement (tailles, bornes, quotas par rubrique, graine)."""
    n_test: int = 10
    test_min_comments: int = 30
    test_comments: int = 500
    max_per_section: int = 2
    train_comments: int = 1000
    train_min_comments: int = 5
    train_max_comments: int = 80
    seed: int = 2026


def build_plan(corpus: Corpus, cfg: PlanConfig = PlanConfig()) -> list[PlanItem]:
    """Choisit les articles de test puis d'entraînement.

    Test : articles denses, récents et à fils imbriqués d'abord, au plus
    ``max_per_section`` par rubrique. Entraînement : rubriques prises à tour de
    rôle (ordre tiré avec ``seed``) jusqu'au budget de commentaires.
    """
    def item(pid: str, split: str) -> PlanItem:
        """Construit le ``PlanItem`` d'un article."""
        p = corpus.posts[pid]
        return PlanItem(pid, split, corpus.origin[pid], len(corpus.comments[pid]), p.section_id or NO_SECTION)

    commented = [pid for pid, th in corpus.comments.items() if th]
    # --- test : denses, récents, fils connus d'abord, diversité des rubriques
    dense = [pid for pid in commented if len(corpus.comments[pid]) >= cfg.test_min_comments]
    epoch = datetime.min.replace(tzinfo=timezone.utc)

    def recency(pid: str):
        """Clé de tri : date de publication, puis fil imbriqué, puis identifiant."""
        p = corpus.posts[pid]
        return (p.published_at or epoch, p.hierarchy is Hierarchy.NESTED, pid)

    dense.sort(key=recency, reverse=True)
    test: list[str] = []
    per_section: dict[str, int] = defaultdict(int)
    total = 0
    for pid in dense:
        if len(test) >= cfg.n_test or total >= cfg.test_comments:
            break
        sec = corpus.posts[pid].section_id or NO_SECTION
        if per_section[sec] >= cfg.max_per_section:
            continue
        test.append(pid)
        per_section[sec] += 1
        total += len(corpus.comments[pid])

    # --- entraînement : rubriques à tour de rôle
    rng = random.Random(cfg.seed)
    by_section: dict[str, list[str]] = defaultdict(list)
    for pid in sorted(set(commented) - set(test)):
        if not cfg.train_min_comments <= len(corpus.comments[pid]) <= cfg.train_max_comments:
            continue
        by_section[corpus.posts[pid].section_id or NO_SECTION].append(pid)
    for pids in by_section.values():
        rng.shuffle(pids)
    sections = sorted(by_section)
    rng.shuffle(sections)
    train: list[str] = []
    total = 0
    while total < cfg.train_comments and any(by_section.values()):
        for sec in sections:
            if by_section[sec] and total < cfg.train_comments:
                pid = by_section[sec].pop()
                train.append(pid)
                total += len(corpus.comments[pid])
    return [item(p, "test") for p in test] + [item(p, "train") for p in train]


def plan_to_json(items: list[PlanItem], cfg: PlanConfig, sources: list[str]) -> dict:
    """Sérialise le plan (date de création, configuration, sources, articles)."""
    return {"created_at": datetime.now(timezone.utc).isoformat(), "config": asdict(cfg),
            "sources": sources, "articles": [asdict(i) for i in items]}


def load_plan(data: dict) -> list[PlanItem]:
    """Relit la liste des ``PlanItem`` depuis un ``plan.json`` déjà décodé."""
    return [PlanItem(**a) for a in data["articles"]]


def summarize(items: list[PlanItem]) -> dict:
    """Comptes par split : articles, commentaires, rubriques distinctes."""
    out: dict = {}
    for split in ("test", "train"):
        sel = [i for i in items if i.split == split]
        out[split] = {"articles": len(sel), "commentaires": sum(i.n_comments for i in sel),
                      "rubriques": len({i.section for i in sel})}
    return out


def write_plan(path, items, cfg, sources, force=False) -> None:
    """Écrit ``plan.json`` ; refuse d'écraser un plan existant sans ``force`` (test gelé)."""
    from pathlib import Path

    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(f"{path} existe déjà : le plan est gelé (utiliser --force pour le refaire, "
                              "ce qui change le jeu de test)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan_to_json(items, cfg, sources), ensure_ascii=False, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Extension de l'entraînement (le test n'est jamais modifié)
# --------------------------------------------------------------------------- #
@dataclass
class ExtendConfig:
    """Ajouter à l'entraînement des articles **denses**, comme ceux du test.

    Pourquoi : le test est fait de longs débats (33 à 178 commentaires) alors que
    l'entraînement de base privilégie des articles de 5 à 80 commentaires ; les
    deux ne se ressemblent pas (part de hors-sujet notamment). On ajoute donc des
    articles du même genre que le test, **jamais** ceux du test, tirés par rubrique
    à tour de rôle (graine fixe), récents et à fils connus d'abord.
    """

    min_comments: int = 30
    max_comments: int = 150
    comments: int = 400          # budget de commentaires ajoutés
    max_per_section: int = 2
    seed: int = 2027


def extend_plan(corpus: Corpus, items: list[PlanItem], cfg: ExtendConfig = ExtendConfig()) -> list[PlanItem]:
    """Renvoie les articles **à ajouter** (split ``train``), sans toucher à ``items``."""
    taken = {i.post_id for i in items}
    epoch = datetime.min.replace(tzinfo=timezone.utc)
    cands = [pid for pid, th in corpus.comments.items()
             if pid not in taken and cfg.min_comments <= len(th) <= cfg.max_comments]
    rng = random.Random(cfg.seed)
    rng.shuffle(cands)  # départage stable des égalités
    cands.sort(key=lambda pid: (corpus.posts[pid].hierarchy is Hierarchy.NESTED,
                                corpus.posts[pid].published_at or epoch), reverse=True)
    added: list[PlanItem] = []
    per_section: dict[str, int] = defaultdict(int)
    total = 0
    for pid in cands:
        if total >= cfg.comments:
            break
        sec = corpus.posts[pid].section_id or NO_SECTION
        if per_section[sec] >= cfg.max_per_section:
            continue
        n = len(corpus.comments[pid])
        added.append(PlanItem(pid, "train", corpus.origin[pid], n, sec))
        per_section[sec] += 1
        total += n
    return added


def write_extension(path, added: list[PlanItem], cfg: ExtendConfig) -> dict:
    """Ajoute ``added`` à la fin de ``plan.json`` et journalise l'extension.

    Vérifie que la partie existante (test compris) est restée identique.
    """
    from pathlib import Path

    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    before = list(data["articles"])
    known = {a["post_id"] for a in before}
    if any(i.post_id in known for i in added):
        raise ValueError("un article à ajouter figure déjà dans le plan")
    data["articles"] = before + [asdict(i) for i in added]
    data.setdefault("extensions", []).append({
        "created_at": datetime.now(timezone.utc).isoformat(), "config": asdict(cfg),
        "added": len(added), "comments": sum(i.n_comments for i in added),
    })
    assert data["articles"][: len(before)] == before  # rien d'existant n'a bougé
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data
