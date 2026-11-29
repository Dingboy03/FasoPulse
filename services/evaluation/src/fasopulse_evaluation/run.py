"""Étape 4 — évaluation complète d'un ``Predictor`` sur le split **test** uniquement.

Chaîne (README §6, docs/DECISIONS.md §5) :

1. le split ``test`` du plan (chargé **par l'appelant** via
   :func:`fasopulse_training.data.load_examples`, jamais le train) est
   converti en entrées du modèle (cf. « reconstruction des ModelInput »
   ci-dessous) ;
2. le ``Predictor`` (contrat gelé de ``services/inference-api``, §3) prédit
   par lots ;
3. les métriques de :mod:`fasopulse_evaluation.metrics` sont calculées ;
4. ``metrics.json`` (+ ``report.md``, chiffres uniquement) sont écrits
   dans le dossier de sortie (paramétrable : ``--out``).

**Erreur de distribution** : deux blocs de même structure.

- ``distribution`` : agrégation **CC** (comptage de la position la plus
  probable), conservée **pour comparaison** ;
- ``distribution_pcc`` : agrégation **PCC** (moyenne des probabilités par
  article, ``fasopulse_common.soft_distribution``), **méthode officielle**
  depuis la décision ``docs/DECISIONS.md`` du 2026-11-13. Elle porte en plus
  ``all.mean_mae_ci`` : intervalle de confiance à 95 % du MAE, bootstrap
  **par article** (:func:`fasopulse_evaluation.metrics.bootstrap_ci`, même
  graine ``seed`` que ``macro_f1_ci``).

Même règle d'exclusion dans les deux blocs : un article sans commentaire
dans la portée (``all`` : toutes les positions ; ``on_topic`` : hors
``hors_sujet``) a ``mae``/``max_abs`` = ``None`` et sort des moyennes.

**Reconstruction des ModelInput** : ``Example`` conserve ``context`` (texte
joint ``titre [ | parent]``) et ``target``, mais pas les ``context_parts``.
On reconstruit ``context_parts=(example.context,)``, version = celle du
``Predictor`` (son ``run.json``) :

- en **v1** (titre seul), c'est une reconstruction **exacte** :
  ``ModelInput.context(sep)`` redonne le seul titre, la paire de séquences
  (contexte, commentaire) est identique à l'entraînement ;
- en **v2**, le titre et le parent ne sont plus distinguables à partir du
  seul texte joint (le titre peut contenir le séparateur) : le contexte est
  passé **comme une seule séquence** contenant déjà ``titre | parent``. La
  prédiction reçoit le même texte, mais ``truncation="longest_first"`` tronque
  alors le contexte entier au lieu du seul titre. Biais accepté et tracé :
  le corpus actuel est en v1 (docs/DECISIONS.md §7 : v2 non évaluable en
  l'état), v1 reste la référence.

**Ironie / toxique** : les champs valent ``None`` quand le modèle ne les
prédit pas. Comportement figé : si **aucune** prédiction ne porte une
probabilité, le F1 correspondant est noté ``null`` (non calculable) ; si une
prédiction a ``None``, elle compte comme « non prédite » (Faux) ; la
prédiction est positive quand la probabilité est **≥ seuil** (0,5 par défaut).

**Rien n'est réglé sur le test** : aucune probabilité, aucun poids, aucun
seuil n'en provient ; seule la mesure y est calculée.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol, Sequence

from fasopulse_common import InputVersion, ModelInput

from fasopulse_inference.predictor import Prediction

from .metrics import (
    LABELS,
    accuracy,
    article_errors,
    article_errors_pcc,
    binary_f1,
    bootstrap_ci,
    confusion,
    macro_f1,
    per_class,
)


class PredictorLike(Protocol):
    """Minimum requis d'un Predictor ici (contrat gelé vérifié par les baselines)."""

    run_id: str
    version: str

    def predict(self, inputs: list[ModelInput]) -> list[Prediction]: ...


class ExempleLike(Protocol):
    """Champs utilisés de ``Example`` (cf. fasopulse_training.data)."""

    comment_id: str
    post_id: str
    context: str
    target: str
    label: int
    ironie: bool
    toxique: bool


#: Clés exactes de ``metrics.json`` (contrat README §6, figé par test).
#: ``distribution_pcc`` (méthode officielle depuis la décision du
#: 2026-11-13) suit ``distribution`` (CC, comparaison).
CHAMPS_METRICS: tuple[str, ...] = (
    "run_id", "version", "n_comments", "n_articles", "accuracy", "macro_f1",
    "macro_f1_ci", "per_class", "confusion", "ironie_f1", "toxique_f1",
    "distribution", "distribution_pcc", "created_at",
)

#: Décimales conservées à l'écriture (les moyennes sont des rapports ; la
#: précision au-delà n'a aucun sens pour des pourcentages agrégés).
DECIMALES = 4


# --------------------------------------------------------------------------- #
# Étape 4a — entrées du modèle à partir des exemples du test
# --------------------------------------------------------------------------- #
def build_inputs(
    examples: Sequence[ExempleLike], version: InputVersion | str
) -> list[ModelInput]:
    """Reconstruit les ``ModelInput`` documentés en en-tête de module.

    ``context_parts=(example.context,)`` : le texte joint est conservé tel
    quel (v1 exact, v2 contexte fusionné — voir l'en-tête). Aucune normalisation
    de plus : ``Example`` est déjà normalisé par ``fasopulse_common``.
    """
    version = InputVersion(version)
    return [
        ModelInput(ex.comment_id, version, (ex.context,), ex.target) for ex in examples
    ]


# --------------------------------------------------------------------------- #
# Étape 4b — calcul des métriques du test
# --------------------------------------------------------------------------- #
def _macro_f1_tirage(
    tirage: dict[str, tuple[list[str], list[str]]],
) -> float:
    """Métrique du bootstrap : macro-F1 du **rééchantillon d'articles**."""
    gold: list[str] = []
    pred: list[str] = []
    for _, (pred_list, gold_list) in tirage.items():
        pred.extend(pred_list)
        gold.extend(gold_list)
    return macro_f1(gold, pred)


def _mae_pcc_tirage(
    tirage: dict[str, tuple[list[dict[str, float]], list[str]]],
) -> float | None:
    """Métrique du bootstrap : MAE « all » **PCC** du rééchantillon d'articles."""
    return article_errors_pcc(tirage)["all"]["mean_mae"]


def _blocs_pcc(
    by_article_pcc: dict[str, tuple[list[dict[str, float]], list[str]]],
    *,
    bootstrap_n: int,
    seed: int,
) -> dict[str, dict]:
    """``distribution_pcc`` : blocs PCC + ``mean_mae_ci`` dans le bloc ``all``.

    L'ordre des clés est figé : ``mean_mae``, ``mean_max_abs``,
    ``mean_mae_ci``, ``per_article`` (bloc ``all``) ; le bloc ``on_topic``
    garde la forme de :func:`article_errors_pcc` (sans intervalle, comme
    ``distribution.on_topic``).
    """
    pcc = article_errors_pcc(by_article_pcc)
    bloc_all = pcc["all"]
    intervalle = (
        list(bootstrap_ci(by_article_pcc, _mae_pcc_tirage, n=bootstrap_n, seed=seed))
        if bloc_all["mean_mae"] is not None
        else None
    )
    return {
        "all": {
            "mean_mae": bloc_all["mean_mae"],
            "mean_max_abs": bloc_all["mean_max_abs"],
            "mean_mae_ci": intervalle,
            "per_article": bloc_all["per_article"],
        },
        "on_topic": pcc["on_topic"],
    }


def _probabilite_drapeau(probas: Sequence[float | None], seuil: float) -> list[bool]:
    """Drapeaux prédits : probabilité ≥ seuil ; ``None`` compte comme non prédit."""
    return [v is not None and v >= seuil for v in probas]


def evaluate(
    predictor: PredictorLike,
    test_examples: Sequence[ExempleLike],
    *,
    threshold: float = 0.5,
    bootstrap_n: int = 1000,
    seed: int = 2026,
    chunk: int = 256,
) -> dict[str, Any]:
    """Évalue un ``Predictor`` sur les exemples du **split test** seulement."""
    if chunk < 1:
        raise ValueError("chunk : doit être ≥ 1")
    if not test_examples:
        raise ValueError("evaluate : exemples du test attendus")
    try:
        version = InputVersion(predictor.version)
    except ValueError as exc:
        raise ValueError("version du prédicteur : attendu « v1 » ou « v2 »") from exc

    entrees = build_inputs(test_examples, version)
    predictions: list[Prediction] = []
    for debut in range(0, len(entrees), chunk):
        predictions.extend(predictor.predict(entrees[debut:debut + chunk]))
    if len(predictions) != len(entrees):
        raise ValueError("predict : une prédiction par entrée attendue (contrat Predictor)")

    gold_labels = [LABELS[ex.label] for ex in test_examples]
    pred_labels = [p.position for p in predictions]

    # Par article : (positions prédites, positions de référence), ordre du test.
    by_article: dict[str, tuple[list[str], list[str]]] = {}
    for ex, pred in zip(test_examples, predictions):
        pred_list, gold_list = by_article.setdefault(ex.post_id, ([], []))
        pred_list.append(pred.position)
        gold_list.append(LABELS[ex.label])

    # Par article : (probabilités prédites, positions de référence) pour le PCC.
    by_article_pcc: dict[str, tuple[list[dict[str, float]], list[str]]] = {}
    for ex, pred in zip(test_examples, predictions):
        probas_list, gold_list = by_article_pcc.setdefault(ex.post_id, ([], []))
        probas_list.append(pred.probs)
        gold_list.append(LABELS[ex.label])

    ironie_f1 = toxique_f1 = None
    probabilites_ironie = [p.ironie for p in predictions]
    probabilites_toxique = [p.toxique for p in predictions]
    if any(v is not None for v in probabilites_ironie):
        ironie_f1 = binary_f1(
            [ex.ironie for ex in test_examples],
            _probabilite_drapeau(probabilites_ironie, threshold),
        )
    if any(v is not None for v in probabilites_toxique):
        toxique_f1 = binary_f1(
            [ex.toxique for ex in test_examples],
            _probabilite_drapeau(probabilites_toxique, threshold),
        )

    metrics: dict[str, Any] = {
        "run_id": predictor.run_id,
        "version": version.value,
        "n_comments": len(test_examples),
        "n_articles": len(by_article),
        "accuracy": accuracy(gold_labels, pred_labels),
        "macro_f1": macro_f1(gold_labels, pred_labels),
        "macro_f1_ci": list(
            bootstrap_ci(by_article, _macro_f1_tirage, n=bootstrap_n, seed=seed)
        ),
        "per_class": per_class(gold_labels, pred_labels),
        "confusion": confusion(gold_labels, pred_labels),
        "ironie_f1": ironie_f1,
        "toxique_f1": toxique_f1,
        "distribution": article_errors(by_article),
        "distribution_pcc": _blocs_pcc(
            by_article_pcc, bootstrap_n=bootstrap_n, seed=seed
        ),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    return arrondir(metrics)


def arrondir(value: Any, nd: int = DECIMALES) -> Any:
    """Arrondit récursivement les flottants (``None`` et les entiers passent)."""
    if isinstance(value, dict):
        return {cle: arrondir(v, nd) for cle, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [arrondir(v, nd) for v in value]
    if isinstance(value, float):
        return round(value, nd)
    return value


# --------------------------------------------------------------------------- #
# Étape 4c — écriture : metrics.json + report.md (chiffres uniquement)
# --------------------------------------------------------------------------- #
def _cellule(valeur: Any) -> str:
    """Cellule du rapport : « — » si non calculable, sinon le chiffre."""
    return "—" if valeur is None else f"{valeur:.4f}"


def build_report(metrics: dict[str, Any]) -> str:
    """Rapport markdown : **uniquement des chiffres dans des tableaux**.

    Aucun texte de commentaire, aucun identifiant de commentaire ; les
    valeurs non calculables sont notées « — ».
    """
    label_row = " | ".join(LABELS)
    lignes: list[str] = []
    lignes.append("# Évaluation — test gelé")
    lignes.append(
        f"Run : **{metrics['run_id']}** (version {metrics['version']}) — "
        f"mesuré le {metrics['created_at']}."
    )
    lignes.append("")
    lignes.append(f"Taille du test : **{metrics['n_comments']} commentaires** "
                  f"sur **{metrics['n_articles']} articles**.")
    lignes.append("")
    lignes.append("| métrique | valeur |")
    lignes.append("|---|---|")
    for cle in ("accuracy", "macro_f1", "ironie_f1", "toxique_f1"):
        lignes.append(f"| {cle} | {_cellule(metrics[cle])} |")
    ci = metrics["macro_f1_ci"]
    lignes.append(
        f"| macro_f1_ci (IC 95 %, bootstrap par article) | [{ci[0]}, {ci[1]}] |"
    )
    lignes.append("")
    lignes.append("Par classe :")
    lignes.append("")
    lignes.append("| classe | precision | recall | f1 | support |")
    lignes.append("|---|---|---|---|---|")
    for label in LABELS:
        cls = metrics["per_class"][label]
        lignes.append(
            f'| {label} | {_cellule(cls["precision"])} | {_cellule(cls["recall"])} |'
            f' {_cellule(cls["f1"])} | {cls["support"]} |'
        )
    lignes.append("")
    lignes.append(f"Confusion (lignes = vérité, colonnes = prédiction `{label_row}`) :")
    lignes.append("")
    lignes.append("| truth \\ pred | " + label_row + " |")
    lignes.append("|---|" + "---|" * len(LABELS))
    for label, row in zip(LABELS, metrics["confusion"]):
        lignes.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")
    lignes.append("")
    lignes = lignes + _bloc_rapport(
        "Erreur sur les % par article", "PCC (moyenne des probabilités)",
        metrics["distribution_pcc"], avec_ic=True,
    )
    lignes = lignes + _bloc_rapport(
        "Erreur sur les % par article", "comptage (comparaison)",
        metrics["distribution"], avec_ic=False,
    )
    return "\n".join(lignes)


def _titre_portee(portee: str) -> str:
    """Libellé lisible d'une portée (``all`` / ``on_topic``)."""
    return "toutes positions" if portee == "all" else "positions d'avis (hors hors_sujet)"


def _bloc_rapport(intitule: str, methode: str, blocs: dict, *, avec_ic: bool) -> list[str]:
    """Lignes du rapport pour un bloc de distribution (PCC officiel, ou CC comparaison).

    La première ligne de chaque portée porte **l'intitulé exact**
    « Erreur sur les % par article » suivi de la méthode : le rapport met
    PCC (méthode officielle) **avant** CC (comptage, comparaison).
    """
    lignes: list[str] = []
    for portee, block in blocs.items():
        titre = _titre_portee(portee)
        intervalle = ""
        if avec_ic and block.get("mean_mae_ci"):
            bas, haut = block["mean_mae_ci"]
            intervalle = f" [IC 95 % {_cellule(bas)}, {_cellule(haut)}]"
        lignes.append(
            f"{intitule} — {methode}, {titre} : "
            f"mean_mae = {_cellule(block['mean_mae'])}{intervalle}, "
            f"mean_max_abs = {_cellule(block['mean_max_abs'])}"
        )
        lignes.append("")
        lignes.append("| article | mae | max_abs | n |")
        lignes.append("|---|---|---|---|")
        for post_id, article in block["per_article"].items():
            lignes.append(
                f"| `{post_id}` | {_cellule(article['mae'])} |"
                f' {_cellule(article["max_abs"])} | {article["n"]} |'
            )
        lignes.append("")
    return lignes



def write_outputs(metrics: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Écrit ``metrics.json`` (contrat exact) et ``report.md`` dans ``out_dir``.

    Les clés de ``metrics.json`` suivent exactement :data:`CHAMPS_METRICS`
    (contrat README §6).
    """
    if list(metrics) != list(CHAMPS_METRICS):
        raise ValueError("metrics : clés du contrat attendues (README §6)")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chemin_json = out_dir / "metrics.json"
    chemin_json.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    chemin_report = out_dir / "report.md"
    chemin_report.write_text(build_report(metrics), encoding="utf-8")
    return chemin_json, chemin_report
