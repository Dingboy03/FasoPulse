"""Étape 4 — les statistiques affichées pendant l'annotation.

Calculées à partir du plan, du corpus et du ``AnnotationStore`` : progression
(par split, par article), répartition des labels, ironie/toxique, et rythme
(annotations par heure, secondes par commentaire). Le rythme ignore les pauses :
un écart de plus de ``PAUSE_S`` entre deux validations n'est pas compté.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone

from fasopulse_common import POSITIONS, distribution

from .corpus import Corpus
from .plan import PlanItem
from .store import AnnotationStore

PAUSE_S = 300


def article_progress(item: PlanItem, corpus: Corpus, store: AnnotationStore) -> dict:
    """Avancement d'un article : total, annotés, inexploitable, terminé."""
    ids = [c.comment_id for c in corpus.comments.get(item.post_id, [])]
    done = sum(1 for i in ids if i in store.annotations)
    note = store.notes.get(item.post_id)
    unusable = bool(note and note.unusable)
    return {"total": len(ids), "done": done, "unusable": unusable,
            "complete": unusable or (bool(ids) and done == len(ids))}


def compute_stats(plan: list[PlanItem], corpus: Corpus, store: AnnotationStore, now: datetime | None = None) -> dict:
    """Statistiques agrégées par split : avancement, labels, rythme d'annotation."""
    now = now or datetime.now(timezone.utc)
    split_of = {c.comment_id: it.split for it in plan for c in corpus.comments.get(it.post_id, [])}
    out: dict = {"splits": {}, "labels": {}, "rythme": {}}
    for split in ("test", "train"):
        items = [it for it in plan if it.split == split]
        prog = [article_progress(it, corpus, store) for it in items]
        usable = {c.comment_id for it, pr in zip(items, prog) if not pr["unusable"]
                  for c in corpus.comments.get(it.post_id, [])}
        anns = [a for cid, a in store.annotations.items() if split_of.get(cid) == split and cid in usable]
        dist = distribution(a.position for a in anns)
        out["splits"][split] = {
            "articles": len(items), "articles_finis": sum(p["complete"] for p in prog),
            "commentaires": sum(p["total"] for p in prog if not p["unusable"]),
            "annotes": len(anns),
            "positions": {p.value: dist.counts[p] for p in POSITIONS},
            "ironie": sum(a.ironie for a in anns), "toxique": sum(a.toxique for a in anns),
        }
    times = sorted(a.annotated_at for a in store.history if a.annotated_at)
    gaps = [(b - a).total_seconds() for a, b in zip(times, times[1:]) if (b - a).total_seconds() <= PAUSE_S]
    today = sum(1 for t in times if t.date() == now.date())
    last_hour = sum(1 for t in times if now - t <= timedelta(hours=1))
    out["rythme"] = {
        "aujourd_hui": today, "derniere_heure": last_hour,
        "secondes_par_commentaire": round(sum(gaps) / len(gaps), 1) if gaps else None,
        "temps_actif_min": round(sum(gaps) / 60, 1),
    }
    remaining = sum(max(0, s["commentaires"] - s["annotes"]) for s in out["splits"].values())
    spc = out["rythme"]["secondes_par_commentaire"]
    out["rythme"]["restant_estime_h"] = round(remaining * spc / 3600, 1) if spc else None
    return out
