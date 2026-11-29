"""Étape 1a — métriques d'évaluation, en Python pur.

Pas de scikit-learn : chaque formule est courte, codée ici et vérifiée à la
main dans les tests (cas calculés un par un, cf. README §3 et §7).

Contenu, dans l'ordre de lecture :

- ``LABELS`` : labels canoniques **dérivés** de :data:`fasopulse_common.POSITIONS`
  (journal de relecture T3 du 2026-11-02 : pas de nouvelle constante de labels
  recopiée à la main) ;
- ``confusion``, ``per_class``, ``macro_f1``, ``accuracy`` : qualité de
  classement par commentaire ;
- ``binary_f1`` : F1 d'un attribut booléen (ironie, toxique) ;
- ``article_errors`` : erreur de distribution **par article** (métrique
  produit, docs/DECISIONS.md §5), calculée deux fois : toutes positions,
  puis sur les positions ``among`` (par défaut : hors ``hors_sujet``) ;
  c'est l'agrégation **CC** (comptage de la position la plus probable) ;
- ``article_errors_pcc`` : même erreur, agrégation **PCC** (moyenne des
  probabilités, décision docs/DECISIONS.md du 2026-11-13) : méthode
  **officielle** depuis cette date, CC restant calculé pour comparaison ;
- ``bootstrap_ci`` : intervalle de confiance par rééchantillonnage des
  **articles** (jamais des commentaires), reproductible à graine fixe.

Les marqueurs arithmétiques : ``None`` signifie « non calculable »
(règle AGENTS n° 9 : ne jamais inventer un résultat), jamais 0.
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from fasopulse_common import (
    POSITIONS,
    EmptyDistributionError,
    Position,
    distribution,
    distribution_error,
    soft_distribution,
)

#: Labels canoniques, dans l'ordre des indices du classifieur (0..3).
#: Dérivés du schéma gelé : impossible de diverger de l'ordre canonique
#: de :data:`fasopulse_common.POSITIONS` sans le voir dans les tests.
LABELS: tuple[str, ...] = tuple(position.value for position in POSITIONS)

#: Portée « hors hors_sujet » : les trois positions d'avis. C'est le défaut
#: du paramètre ``among`` de :func:`article_errors` : le cas « on_topic » du
#: cahier des charges. Avec ``among=POSITIONS``, les deux blocs coïncident.
ON_TOPIC: tuple[Position, ...] = tuple(
    position for position in POSITIONS if position is not Position.HORS_SUJET
)


def _check_paires(gold: Sequence[Any], pred: Sequence[Any], origine: str) -> None:
    """Longueurs égales et non vides ; sinon erreur explicite (sans aucun texte)."""
    if len(gold) != len(pred):
        raise ValueError(f"{origine} : gold et pred doivent avoir la même longueur")
    if not gold:
        raise ValueError(f"{origine} : au moins une observation attendue")


# --------------------------------------------------------------------------- #
# Étape 1b — qualité de classement par commentaire
# --------------------------------------------------------------------------- #
def confusion(
    gold: Sequence[str | Position],
    pred: Sequence[str | Position],
    labels: Sequence[str] = LABELS,
) -> list[list[int]]:
    """Matrice de confusion : **les lignes sont la vérité**, les colonnes la prédiction.

    La matrice couvre **toujours** toutes les classes de ``labels`` (4×4 par
    défaut, zéros compris). Un label hors ``labels`` (gold ou pred) lève
    ``ValueError`` : rien n'est silencieusement ignoré.
    """
    _check_paires(gold, pred, "confusion")
    index = {label: i for i, label in enumerate(labels)}
    matrice = [[0] * len(labels) for _ in labels]
    for vrai, chiffré in zip(gold, pred):
        ligne = index.get(str(vrai))
        col = index.get(str(chiffré))
        if ligne is None or col is None:
            connus = ", ".join(labels)
            raise ValueError(f"confusion : label inconnu (attendu : {connus})")
        matrice[ligne][col] += 1
    return matrice


def per_class(
    gold: Sequence[str | Position],
    pred: Sequence[str | Position],
    labels: Sequence[str] = LABELS,
) -> dict[str, dict]:
    """Précision, rappel, F1 et support par classe.

    - ``support`` : effectif de la classe dans ``gold`` (lignes de vérité) ;
    - précision ou rappel non calculable (dénominateur nul) → ``None`` ;
    - F1 : ``None`` si précision **et** rappel sont tous deux ``None``
      (classe entièrement absente) ; si l'un des deux est ``None``, l'autre
      vaut 0 (aucun vrai positif possible) et le F1 vaut 0.0 ;
    - cas standard précision = rappel = 0 (classe présente mais jamais
      prédite correctement) → F1 = 0.0 (limite de la moyenne harmonique).
    """
    matrice = confusion(gold, pred, labels)
    out: dict[str, dict] = {}
    for i, label in enumerate(labels):
        vp = matrice[i][i]
        faux_pos = sum(matrice[l][i] for l in range(len(labels))) - vp
        faux_neg = sum(matrice[i]) - vp
        precision = vp / (vp + faux_pos) if (vp + faux_pos) else None
        rappel = vp / (vp + faux_neg) if (vp + faux_neg) else None
        if precision is None and rappel is None:
            f1 = None
        else:
            p = precision or 0.0
            r = rappel or 0.0
            f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        out[label] = {
            "precision": precision,
            "recall": rappel,
            "f1": f1,
            "support": sum(matrice[i]),  # effectif de la classe dans gold
        }
    return out


def macro_f1(
    gold: Sequence[str | Position],
    pred: Sequence[str | Position],
    labels: Sequence[str] = LABELS,
) -> float:
    """Moyenne des F1 des classes **présentes dans gold** seulement.

    Une classe très rare et présente reste comptée à poids égal : c'est le
    choix du cahier des charges (README §3). Une classe absente de ``gold``
    ne peut pas faire baisser la moyenne : son F1 y est ``None``.
    """
    classes = per_class(gold, pred, labels)
    presentes = [classes[label]["f1"] for label in labels if classes[label]["support"]]
    if not presentes:
        raise ValueError("macro_f1 : au moins une classe présente dans gold")
    return sum(presentes) / len(presentes)  # type: ignore[arg-type,type-var]


def accuracy(gold: Sequence[str | Position], pred: Sequence[str | Position]) -> float:
    """Part de classements exacts."""
    _check_paires(gold, pred, "accuracy")
    return sum(1 for vrai, chiffré in zip(gold, pred) if str(vrai) == str(chiffré)) / len(gold)


def binary_f1(gold: Sequence[bool], pred: Sequence[bool]) -> float | None:
    """F1 de la classe positive (``True``) : ironie, toxique.

    - aucun positif de part et d'autre (aucune observation ni prédiction
      positive) → ``None`` : le F1 n'a pas de sens, on refuse d'inventer 0 ;
    - un positif prédit mais aucun positif vrai (ou l'inverse) → F1 = 0.0.
    """
    _check_paires(gold, pred, "binary_f1")
    vp = sum(1 for vrai, chiffré in zip(gold, pred) if vrai and chiffré)
    faux_pos = sum(1 for vrai, chiffré in zip(gold, pred) if chiffré and not vrai)
    faux_neg = sum(1 for vrai, chiffré in zip(gold, pred) if vrai and not chiffré)
    if vp + faux_pos == 0 and vp + faux_neg == 0:
        return None
    if vp == 0:
        return 0.0
    precision = vp / (vp + faux_pos)
    rappel = vp / (vp + faux_neg)
    return 2 * precision * rappel / (precision + rappel)


# --------------------------------------------------------------------------- #
# Étape 1c — erreur de distribution, par article (métrique produit)
# --------------------------------------------------------------------------- #
def _erreur_article(
    pred_positions: Sequence[str | Position],
    gold_positions: Sequence[str | Position],
    labels: Sequence[Position | str],
) -> tuple[float, float] | None:
    """Erreur de distribution d'un article : ``(mae, max_abs)`` en points, ou ``None``.

    ``None`` quand les positions retenues ne contiennent **aucun** commentaire
    prédit (ou de référence) : les pourcentages y sont indéfinis
    (:class:`~fasopulse_common.EmptyDistributionError`), on n'invente pas de 0.
    """
    try:
        erreur = distribution_error(
            distribution(pred_positions), distribution(gold_positions), labels
        )
    except EmptyDistributionError:
        return None
    return erreur.mae, erreur.max_abs


def _erreur_article_pcc(
    pred_probas: Sequence[Mapping[str, float]],
    gold_positions: Sequence[str | Position],
    labels: Sequence[Position | str],
) -> tuple[float, float] | None:
    """Erreur de distribution PCC d'un article : ``(mae, max_abs)``, ou ``None``.

    La prédiction de l'article est une :class:`~fasopulse_common.SoftDistribution`
    obtenue par ``soft_distribution`` (somme des probabilités de ses
    commentaires) ; la référence reste ``distribution`` (comptage des
    positions annotées) dont la moyenne par article a les mêmes proportions.

    ``None`` dans le **même cas d'exclusion** que :func:`_erreur_article` :
    aucune masse de probabilité dans les positions retenues (ex. article
    entièrement ``hors_sujet`` vu « on_topic »). Un lot de probabilités
    invalides (somme ≠ 1) n'est **pas** une exclusion : l'erreur remonte.
    """
    try:
        erreur = distribution_error(
            soft_distribution(pred_probas), distribution(gold_positions), labels
        )
    except EmptyDistributionError:
        return None
    return erreur.mae, erreur.max_abs


def _blocs_erreurs(
    by_article: Mapping[str, tuple[Sequence[Any], Sequence[str | Position]]],
    portees: Mapping[str, tuple[Position, ...]],
    mesure: Callable[[Sequence[Any], Sequence[str | Position], Sequence[Position | str]],
                     tuple[float, float] | None],
) -> dict:
    """Boucle commune CC/PCC : blocs ``{portée: {mean_mae, mean_max_abs, per_article}}``.

    ``mesure(prédiction de l'article, positions de référence, portée)`` reçoit
    le premier élément du tuple de ``by_article`` (positions pour CC,
    probabilités pour PCC) et renvoie ``(mae, max_abs)`` ou ``None``
    (article exclu des moyennes, jamais compté 0).
    """
    out: dict[str, dict] = {}
    for nom, portee in portees.items():
        par_article: dict[str, dict] = {}
        maes: list[float] = []
        maxes: list[float] = []
        for post_id in sorted(by_article):
            prediction, gold_list = by_article[post_id]
            entree: dict[str, Any] = {"mae": None, "max_abs": None, "n": len(gold_list)}
            resultat = mesure(prediction, gold_list, portee)
            if resultat is not None:
                entree["mae"], entree["max_abs"] = resultat
                maes.append(resultat[0])
                maxes.append(resultat[1])
            par_article[post_id] = entree
        out[nom] = {
            "mean_mae": (sum(maes) / len(maes)) if maes else None,
            "mean_max_abs": (sum(maxes) / len(maxes)) if maxes else None,
            "per_article": par_article,
        }
    return out


def article_errors(
    by_article: Mapping[str, tuple[Sequence[str | Position], Sequence[str | Position]]],
    among: Sequence[Position | str] = ON_TOPIC,
) -> dict:
    """Erreur de distribution par article, agrégation **CC**, sous deux formes.

    Entrée : ``{post_id: (positions prédites, positions de référence)}`` —
    l'ordre des éléments du tuple est **(prédiction, vérité)**. Chaque valeur
    passe par :func:`fasopulse_common.distribution_error` (pourcentages,
    points de pourcentage d'écart).

    Sortie, structure **figée par test** :

    ::

        {"all":      {"mean_mae": f, "mean_max_abs": f,
                      "per_article": {post_id: {"mae", "max_abs", "n"}}},
         "on_topic": {… même forme, sur les positions ``among`` …}}

    - ``"all"`` : toutes les positions du schéma ;
    - ``"on_topic"`` : le paramètre ``among`` (défaut : sans ``hors_sujet``) ;
      avec ``among=POSITIONS`` les deux blocs sont identiques ;
    - ``n`` : nombre de commentaires de référence de l'article ;
    - pour un article où la portée est vide (ex. article entièrement
      ``hors_sujet`` vu « on_topic »), ``mae``/``max_abs`` valent ``None`` et
      l'article est **exclu des moyennes** (jamais compté comme 0).

    Cette agrégation est l'ancienne méthode (CC, *classify and count*) :
    conservée telle quelle pour **comparaison** ; la méthode officielle est
    :func:`article_errors_pcc`.
    """
    portees: dict[str, tuple[Position, ...]] = {
        "all": POSITIONS,
        "on_topic": tuple(Position(p) for p in among),
    }
    return _blocs_erreurs(by_article, portees, _erreur_article)


def article_errors_pcc(
    by_article: Mapping[str, tuple[Sequence[Mapping[str, float]], Sequence[str | Position]]],
    among: Sequence[Position | str] = ON_TOPIC,
) -> dict:
    """Erreur de distribution par article, agrégation **PCC** (officielle).

    Entrée : ``{post_id: (probabilités prédites, positions de référence)}`` —
    même ordre **(prédiction, vérité)** que :func:`article_errors`, mais la
    prédiction est la liste des ``Prediction.probs`` des commentaires de
    l'article (une par commentaire).

    La prédiction d'un article est ``soft_distribution`` de ses probabilités
    (masse par position, renormalisée sur la portée) ; la référence est
    ``distribution`` des positions annotées. Sortie de **même forme** que
    :func:`article_errors` (``all`` / ``on_topic``, ``mean_mae``,
    ``mean_max_abs``, ``per_article``), avec la même règle d'exclusion : un
    article sans masse de probabilité dans la portée (ex. que du
    ``hors_sujet`` vu « on_topic ») a ``mae``/``max_abs`` = ``None`` et sort
    des moyennes.

    ``distribution_pcc["all"]["mean_mae_ci"]`` est ajouté par
    :func:`fasopulse_evaluation.run.evaluate` (bootstrap **par article**) ;
    cette fonction reste pure, sans tirage.
    """
    portees: dict[str, tuple[Position, ...]] = {
        "all": POSITIONS,
        "on_topic": tuple(Position(p) for p in among),
    }
    return _blocs_erreurs(by_article, portees, _erreur_article_pcc)


# --------------------------------------------------------------------------- #
# Étape 1d — intervalle de confiance, rééchantillonnage PAR ARTICLE
# --------------------------------------------------------------------------- #
def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Quantile ``q`` ∈ [0, 1] d'une série **déjà triée** (interpolation linéaire)."""
    if not sorted_values:
        raise ValueError("percentile : au moins une valeur")
    if q < 0.0 or q > 1.0:
        raise ValueError("percentile : q doit être dans [0, 1]")
    position = q * (len(sorted_values) - 1)
    bas = math.floor(position)
    haut = math.ceil(position)
    if bas == haut:
        return sorted_values[bas]
    return sorted_values[bas] + (sorted_values[haut] - sorted_values[bas]) * (position - bas)


def bootstrap_ci(
    by_article: Mapping[str, tuple[Sequence[str | Position], Sequence[str | Position]]],
    metric_fn: Callable[[Mapping[str, tuple[Sequence[str | Position], Sequence[str | Position]]]], float | None],
    n: int = 1000,
    seed: int = 2026,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Intervalle de confiance d'une métrique agrégée, par **rééchantillonnage des articles**.

    Les commentaires sont **toujours** tirés avec leur article (décision
    docs/DECISIONS.md §5 : le test gelé est découpé par article) ; seul
    l'échantillon d'articles est recommencé ``n`` fois, avec remise.

    - ``metric_fn`` reçoit le rééchantillon **sous la même forme** que
      ``by_article`` (clés synthétiques : des indices, les articles tirés
      pouvant se répéter) et renvoie un ``float``, ou ``None`` si la métrique
      n'est pas calculable sur ce tirage (elle est alors simplement écartée) ;
    - graine fixe (``seed``) : deux exécutions renvoient le même intervalle ;
    - bornes : quantiles ``alpha/2`` et ``1 − alpha/2`` des valeurs triées.
    """
    if n < 1:
        raise ValueError("bootstrap_ci : n doit être ≥ 1")
    if not 0.0 < alpha < 1.0:
        raise ValueError("bootstrap_ci : alpha doit être dans ]0, 1[")
    articles = sorted(by_article)
    if not articles:
        raise ValueError("bootstrap_ci : au moins un article attendu")
    rng = random.Random(seed)
    valeurs: list[float] = []
    for _ in range(n):
        tirage: dict[str, tuple[Sequence[str | Position], Sequence[str | Position]]] = {}
        for cle, post_id in enumerate(rng.choices(articles, k=len(articles))):
            tirage[str(cle)] = by_article[post_id]  # clés synthétiques : articles répétés
        valeur = metric_fn(tirage)
        if valeur is not None:
            valeurs.append(float(valeur))
    if not valeurs:
        raise ValueError("bootstrap_ci : métrique non calculable sur tous les tirages")
    valeurs.sort()
    return _percentile(valeurs, alpha / 2), _percentile(valeurs, 1.0 - alpha / 2)
