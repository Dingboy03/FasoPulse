"""Étape 2 — accord inter-annotateurs (kappa de Cohen).

Ce module lit ``annotations.jsonl`` (schéma commun, ajout seul) et mesure à
quel point les annotateurs se ressemblent **avant** tout entraînement : c'est
le crédit accordé au gold (docs/DECISIONS.md §5 « Annotation »).

Ordre de lecture :

- ``LABELS`` : repris de :mod:`fasopulse_evaluation.metrics` (dérivé du schéma,
  jamais recopié) ;
- ``cohen_kappa`` : kappa entre deux listes alignées (cas calculés à la main
  dans les tests, dont kappa = 1, kappa = 0 et le cas dégénéré) ;
- ``pairwise_agreement`` : lecture tolérante de ``annotations.jsonl``
  (même esprit que la T1 : une coupure d'écriture ne peut tronquer que la
  dernière ligne, les lignes illisibles sont **ignorées et comptées**),
  puis kappa, accord brut et matrice de confusion pour chaque **paire**
  d'annotateurs qui partagent au moins un commentaire.

**Règle d'auto-accord** (figée par test) : la « base » d'un identifiant
d'annotateur est sa partie avant le premier ``-`` (``A1`` → ``A1``,
``A1-bis`` → ``A1``). Une paire dont les deux noms ont la même base est
marquée ``"auto"`` — c'est l'auto-accord du cahier des charges (un annotateur
et sa propre réannotation) ; les autres paires sont ``"independant"``.

**Sortie agrégée uniquement** : comptes, kappas, matrices par PAIRE
d'annotateurs ; aucun identifiant de commentaire, aucun texte.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from fasopulse_common import Annotation, SchemaError

from .metrics import LABELS, confusion

KAPPA_PARFAIT = 1.0  # convention : deux annotateurs constants d'accord => kappa = 1


def _base(name: str) -> str:
    """Base d'un identifiant d'annotateur : partie avant le premier « - »."""
    return name.split("-", 1)[0]


def cohen_kappa(a: Sequence[str], b: Sequence[str], labels: Sequence[str] = LABELS) -> float:
    """Kappa de Cohen entre deux listes de même longueur de labels.

    ``kappa = (po − pe) / (1 − pe)`` avec l'accord observé ``po`` et l'accord
    attendu par hasard ``pe`` (produit des marges). Cas dégénéré : les deux
    listes sont constantes et identiques (``pe`` = ``po`` = 1) → la formule
    donne 0/0 ; on renvoie ``KAPPA_PARFAIT`` (accord effectivement parfait).
    """
    if len(a) != len(b):
        raise ValueError("cohen_kappa : listes de même longueur attendues")
    if not a:
        raise ValueError("cohen_kappa : au moins une observation attendue")
    matrice = confusion(a, b, labels)
    total = len(a)
    accord_observe = sum(matrice[i][i] for i in range(len(labels))) / total
    accord_attendu = 0.0
    for i in range(len(labels)):
        ligne = sum(matrice[i]) / total          # marge de a pour ce label
        col = sum(matrice[l][i] for l in range(len(labels))) / total  # marge de b
        accord_attendu += ligne * col
    if accord_attendu == 1.0:  # po = 1 ici aussi : kappa indéfini, accord parfait
        return KAPPA_PARFAIT
    return (accord_observe - accord_attendu) / (1.0 - accord_attendu)


# --------------------------------------------------------------------------- #
# Étape 2a — lecture tolérante de annotations.jsonl
# --------------------------------------------------------------------------- #
def _lire_annotations(chemin: Path) -> tuple[list[Annotation], int]:
    """Lit les annotations ligne à ligne, en tolérant les lignes tronquées.

    - ligne vide : ignorée **sans** être comptée ;
    - JSON illisible (coupure d'écriture) : ignorée **et comptée** ;
    - JSON valide hors schéma : ignorée **et comptée**.

    Renvoie ``(annotations valides, nombre de lignes illisibles)``.
    """
    if not chemin.is_file():
        raise FileNotFoundError(
            f"{chemin} : annotations.jsonl attendu (services/annotation, §5)"
        )
    valides: list[Annotation] = []
    illisibles = 0
    with chemin.open("r", encoding="utf-8", errors="replace") as handle:
        for ligne in handle:
            if not ligne.strip():
                continue
            try:
                data = json.loads(ligne)
            except json.JSONDecodeError:
                illisibles += 1
                continue
            try:
                valides.append(Annotation.from_dict(data))
            except (SchemaError, TypeError, ValueError):
                illisibles += 1
    return valides, illisibles


def _grouper_par_annotateur(
    annotations: Sequence[Annotation],
) -> dict[str, dict[str, str]]:
    """Position finale par (commentaire, annotateur) : la dernière ligne gagne.

    Renvoie ``{comment_id: {annotateur: position}}`` (ordre du fichier).
    """
    par_commentaire: dict[str, dict[str, str]] = {}
    for annotation in annotations:
        par_commentaire.setdefault(annotation.comment_id, {})[annotation.annotator] = (
            annotation.position.value
        )
    return par_commentaire


# --------------------------------------------------------------------------- #
# Étape 2b — paires d'annotateurs et accord par paire
# --------------------------------------------------------------------------- #
def _paires(partages: dict[str, dict[str, str]]) -> list[dict]:
    """Kappa, accord brut et matrice de chaque paire partageant ≥ 1 commentaire."""
    noms = sorted({annotateur for anns in partages.values() for annotateur in anns})
    paires: list[dict] = []
    for i, premier in enumerate(noms):
        for second in noms[i + 1:]:
            communs = [
                (anns[premier], anns[second])
                for anns in partages.values()
                if premier in anns and second in anns
            ]
            a = [v for v, _ in communs]
            b = [w for _, w in communs]
            paires.append({
                "annotators": [premier, second],
                "kind": "auto" if _base(premier) == _base(second) else "independant",
                "n_comments": len(communs),
                "raw_agreement": sum(1 for x, y in zip(a, b) if x == y) / len(communs),
                "kappa": cohen_kappa(a, b),
                # lignes = annotators[0], colonnes = annotators[1], ordre LABELS
                "confusion": confusion(a, b),
            })
    return paires


def pairwise_agreement(annotation_dir: Path) -> dict:
    """Accord inter-annotateurs d'un dossier d'annotation (sortie 100 % agrégée).

    Structure renvoyée (figée par test) :

    ::

        {"n_annotations": nombre de lignes valides,
         "unreadable_lines": lignes tronquées / hors schéma ignorées et comptées,
         "n_comments": commentaires annotés (identifiants uniques),
         "n_comments_multi": commentaires annotés par ≥ 2 noms d'annotateurs,
         "n_annotators": noms d'annotateurs distincts,
         "pairs": [{"annotators", "kind" ("auto"|"independant"), "n_comments",
                    "raw_agreement", "kappa", "confusion" (lignes = annotators[0])}, …]}

    Les paires sont triées par ordre alphabétique des (annotateur, annotateur-bis).
    Le « kind » ``auto`` applique la règle de partage de préfixe décrite en
    en-tête de module. Aucun identifiant de commentaire, aucun texte n'en sort.
    """
    annotations, illisibles = _lire_annotations(Path(annotation_dir) / "annotations.jsonl")
    par_commentaire = _grouper_par_annotateur(annotations)
    noms = sorted({annotateur for anns in par_commentaire.values() for annotateur in anns})
    return {
        "n_annotations": len(annotations),
        "unreadable_lines": illisibles,
        "n_comments": len(par_commentaire),
        "n_comments_multi": sum(1 for anns in par_commentaire.values() if len(anns) >= 2),
        "n_annotators": len(noms),
        "pairs": _paires(par_commentaire),
    }
