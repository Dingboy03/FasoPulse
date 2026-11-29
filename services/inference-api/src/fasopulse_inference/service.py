"""Étape 2 — la logique métier ``analyze()`` : d'un post aux pourcentages.

Chaîne : commentaires de requête → ``Comment`` (ids générés ``c1, c2…`` si
absents, vides ignorés) → ``Post`` enveloppe + fil validé →
``build_inputs`` → ``Predictor.predict`` → agrégation
``fasopulse_common.distribution`` (comptage) **et**
``fasopulse_common.soft_distribution`` (moyenne des probabilités) →
**agrégats uniquement**. Aucun HTTP ici : ``api.py`` et d'autres
réutilisateurs peuvent appeler ``analyze`` directement.

Deux lectures de la même prédiction, sans jamais de vue par commentaire :

- **CC** (*classify and count*) : ``counts`` = nombre de commentaires dont la
  position la plus probable est chaque label. Contrat inchangé ;
- **PCC** (*probabilistic classify and count*) : ``percentages`` et
  ``percentages_on_topic`` = moyenne des probabilités par position, arrondie
  au plus fort reste (somme exactement 100). **Méthode officielle depuis le
  2026-11-13** (``docs/DECISIONS.md``) : le comptage efface les positions
  rares (le neutre), la moyenne les conserve. ``percentages`` n'est donc pas
  ``counts / total`` en général.

Comportements définis et figés par des tests :

- **aucun commentaire exploitable** (liste vide, ou tous les commentaires
  vides) : ``EmptyAnalysisError`` → côté API, HTTP 422. On ne publie jamais
  un pourcentage inventé (règle « agrégats uniquement », ``docs/DECISIONS.md``) ;
- **aucun commentaire dont la position la plus probable est sur le sujet** :
  les masses PCC à 4 labels restent publiées, ``percentages_on_topic`` vaut
  ``null`` avec un avertissement. La règle est décidée sur ``counts`` (CC),
  pas sur les masses PCC (contrat README §4, décision 2026-11-13) ;
- **modèle v2 sur un post plat** : repli en v1 (contrat README §4) +
  avertissement. ``model.version`` rapporte *le modèle chargé* (v2) ;
  l'avertissement décrit les entrées réellement utilisées ;
- ``compute_depths`` n'est utile qu'aux postes ``nested`` : sur un post
  ``flat``, ``parent_id``/``depth`` doivent rester ``None`` partout
  (contrat ``libs/common``), donc ils ne sont pas recalculés. La règle
  « ``validate_thread`` après ``compute_depths`` » s'applique au fil imbriqué.

Messages d'erreur : ids d'identifiants générés ou noms de champs seulement,
jamais le texte d'un commentaire.
"""
from __future__ import annotations

import statistics
from typing import Mapping

from fasopulse_common import (
    Hierarchy,
    POSITIONS,
    Position,
    Post,
    Source,
    build_inputs,
    compute_depths,
    distribution,
    soft_distribution,
    validate_thread,
)
from fasopulse_common.schema import Comment
from .predictor import Predictor

# Identifiant et source du ``Post`` enveloppe : la requête d'inférence ne
# transporte ni source ni identifiant d'article. Ces valeurs n'affectent
# aucun calcul (inputs et distribution ne s'en servent pas) ; elles ne
# servent qu'à satisfaire le schéma commun (évolution possible : une
# Source « API » dans le schéma).
POST_ID_RECEPTION = "api:analyse"

SEUIL_ECHANTILLON = 10
AVERT_ECHANTILLON = "échantillon faible (< 10 commentaires)"
AVERT_SANS_FIL = "modèle v2 : post sans fil (hierarchy=flat), entrées v1 utilisées"
# Texte exact (T14) : l'avertissement parle de la **position la plus probable**
# (donc de ``counts``), jamais des masses PCC. Depuis T13, ``percentages_on_topic``
# peut être ``null`` alors que des probabilités restent sur le sujet ; dire
# « tous les commentaires sont hors_sujet » serait alors faux. La règle, elle,
# ne change pas : ``null`` dès qu'aucune position la plus probable n'est sur le
# sujet (dénominateur nul en comptage).
AVERT_HORS_SUJET = (
    "aucun commentaire n'a une position la plus probable sur le sujet : "
    "percentages_on_topic indisponible"
)

#: Labels de la distribution « sur le sujet » (hors_sujet exclu).
SUR_LE_SUJET = (Position.FAVORABLE, Position.DEFAVORABLE, Position.NEUTRE)


class EmptyAnalysisError(ValueError):
    """Aucun commentaire exploitable : la distribution est indéfinie."""


def _champ_optionnel(valeur: object, nom: str) -> str | None:
    """Chaîne non vide ; chaîne vide (ou valeur nulle) → ``None``."""
    if valeur is None:
        return None
    if not isinstance(valeur, str):
        raise ValueError(f"{nom} : chaîne ou null attendu")
    valeur = valeur.strip()
    return valeur or None


def _commentaire_depuis_brut(brut: object) -> tuple[str, str | None, str | None]:
    """Extrait ``(texte, id, parent_id)`` d'un commentaire de requête."""
    if not isinstance(brut, Mapping):
        raise ValueError("comments : chaque commentaire doit être un objet")
    texte = brut.get("text")
    if not isinstance(texte, str):
        raise ValueError("comment.text : chaîne attendue")
    identifiant = _champ_optionnel(brut.get("id"), "comment.id")
    parent = _champ_optionnel(brut.get("parent_id"), "comment.parent_id")
    return texte, identifiant, parent


def _construire_commentaires(
    bruts: list[tuple[str, str | None, str | None]],
) -> list[Comment]:
    """Construit les ``Comment`` du post enveloppe.

    - ids fournis gardés ; ids générés ``c1, c2…`` pour les commentaires sans
      identifiant, **en sautant** les ids déjà fournis (pas de collision) ;
    - les commentaires vides ont déjà été écartés par ``analyze`` (étape 1).
    """
    fournis = {ident for _, ident, _ in bruts if ident is not None}
    utilise: set[str] = set(fournis)
    compteur = 0
    commentaires: list[Comment] = []
    for texte, identifiant, parent in bruts:
        if identifiant is None:
            compteur += 1
            while f"c{compteur}" in utilise:
                compteur += 1
            identifiant = f"c{compteur}"
            utilise.add(identifiant)
        commentaires.append(
            Comment(comment_id=identifiant, post_id=POST_ID_RECEPTION, text=texte, parent_id=parent)
        )
    return commentaires


def analyze(predictor: Predictor, title: str, comments: list[dict], text: str | None = None) -> dict:
    """Analyse un post et renvoie les pourcentages agrégés (contrat README §4).

    ``counts`` compte la position la plus probable (CC) ; ``percentages`` et
    ``percentages_on_topic`` sont la moyenne des probabilités (PCC, méthode
    officielle) — les deux diffèrent en général (``docs/DECISIONS.md``,
    2026-11-13).

    Lève : ``EmptyAnalysisError`` (aucun commentaire exploitable),
    ``ValueError`` (entrée invalide, prédicteur désaligné, probabilités hors
    contrat) et les erreurs du fil (``fasopulse_common.ThreadError``,
    ``SchemaError``), qui remontent telles quelles — leurs messages ne
    contiennent jamais de texte.

    Ordre des clés de la réponse = ordre du contrat :
    ``total, counts, percentages, percentages_on_topic, ironie_rate,
    toxique_rate, confidence, model, warnings``.
    """
    # Étape 0 — validation minimale des chaînes et du prédicteur.
    if not isinstance(title, str):
        raise ValueError("title : chaîne attendue")
    if text is not None and not isinstance(text, str):
        raise ValueError("text : chaîne ou null attendue")
    if not isinstance(comments, list):
        raise ValueError("comments : liste attendue")
    version_modele = predictor.version
    if version_modele not in ("v1", "v2"):
        raise ValueError("predictor.version : attendu « v1 » ou « v2 »")

    # Étape 1 — commentaires : extraction, vides ignorés (comptés), ids générés.
    bruts: list[tuple[str, str | None, str | None]] = []
    vides = 0
    for brut in comments:
        texte, identifiant, parent = _commentaire_depuis_brut(brut)
        if not texte.strip():
            vides += 1  # ignoré : jamais soumis au modèle ni publié
            continue
        bruts.append((texte, identifiant, parent))
    if not bruts:
        raise EmptyAnalysisError(
            "aucun commentaire exploitable : liste vide ou tous les commentaires vides"
        )
    commentaires = _construire_commentaires(bruts)

    # Étape 2 — post enveloppe + fil validé (validate_thread APRÈS compute_depths).
    hierarchy = Hierarchy.NESTED if any(c.parent_id is not None for c in commentaires) else Hierarchy.FLAT
    poste = Post(
        post_id=POST_ID_RECEPTION,
        source=Source.LEFASO,  # source inconnue : voir POST_ID_RECEPTION
        title=title,
        hierarchy=hierarchy,
        text=text,
    )
    if hierarchy is Hierarchy.NESTED:
        # Depth recalculé depuis parent_id (racine 0) ; indispensable à v2
        # et exigé par validate_thread sur les postes imbriqués. En flat,
        # parent_id/depth restent None (contrat libs/common).
        commentaires = compute_depths(commentaires)
    validate_thread(poste, commentaires)

    # Étape 3 — entrées du modèle ; v2 sur post plat → v1 + avertissement (§4).
    avertissements: list[str] = []
    version = version_modele
    if version == "v2" and poste.hierarchy is Hierarchy.FLAT:
        avertissements.append(AVERT_SANS_FIL)
        version = "v1"
    entrees = build_inputs(poste, commentaires, version)

    # Étape 4 — prédictions ; alignement contrôlé (protocole Predictor).
    predictions = predictor.predict(entrees)
    if len(predictions) != len(entrees):
        raise ValueError(
            f"prédicteur : {len(predictions)} prédictions pour {len(entrees)} entrées"
        )

    # Étape 5 — agrégation : deux lectures, agrégats seulement.
    #   * CC  : ``distribution`` compte la position la plus probable → ``counts``
    #           (contrat inchangé, position indiquée par la prédiction) ;
    #   * PCC : ``soft_distribution`` additionne les probabilités → ``percentages``
    #           et ``percentages_on_topic`` (méthode officielle, DECISIONS.md
    #           2026-11-13).
    repartition = distribution(p.position for p in predictions)
    counts = {position.value: repartition.counts[position] for position in POSITIONS}
    masses = soft_distribution(p.probs for p in predictions)
    pourcentages = {
        position.value: valeur for position, valeur in masses.percentages(POSITIONS).items()
    }
    # Règle inchangée, décidée sur ``counts`` (CC) et non sur les masses PCC :
    # sans aucune position la plus probable sur le sujet, le mode « sur le
    # sujet » n'a pas de dénominateur → ``null`` + avertissement.
    if sum(repartition.counts[position] for position in SUR_LE_SUJET) == 0:
        sur_sujet = None  # dénominateur nul : rien n'est inventé, avertissement
        avertissements.append(AVERT_HORS_SUJET)
    else:
        # Mêmes masses PCC, renormalisées sans ``hors_sujet``. Si un prédicteur
        # incohérent annonce une position sur le sujet sans aucune masse sur le
        # sujet, ``EmptyDistributionError`` remonte : aucun chiffre inventé.
        sur_sujet = {
            position.value: valeur
            for position, valeur in masses.percentages(SUR_LE_SUJET).items()
        }

    # Étape 6 — taux ironie/toxique : moyenne des probabilités parmi les
    # commentaires où le modèle prédit l'attribut (les autres sont ``None``) ;
    # ``null`` si l'attribut n'est prédit sur aucun commentaire.
    def _taux(champ: str) -> float | None:
        presents = [v for v in (getattr(p, champ) for p in predictions) if v is not None]
        return round(statistics.fmean(presents), 3) if presents else None

    max_probas = [max(p.probs.values()) for p in predictions]
    confidence = {
        "mean_max_prob": round(statistics.fmean(max_probas), 3),
        "low_confidence_share": round(sum(1 for p in max_probas if p < 0.5) / len(max_probas), 3),
    }

    if len(predictions) < SEUIL_ECHANTILLON:
        avertissements.insert(0, AVERT_ECHANTILLON)
    if vides:
        avertissements.append(
            f"{vides} commentaire vide ignoré" if vides == 1 else f"{vides} commentaires vides ignorés"
        )

    return {
        "total": len(predictions),
        "counts": counts,
        "percentages": pourcentages,
        "percentages_on_topic": sur_sujet,
        "ironie_rate": _taux("ironie"),
        "toxique_rate": _taux("toxique"),
        "confidence": confidence,
        "model": {"run_id": predictor.run_id, "version": version_modele},
        "warnings": avertissements,
    }
