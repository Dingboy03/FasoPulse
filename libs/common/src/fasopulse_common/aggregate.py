"""Agrégation : distribution des positions d'un post et erreur de distribution.

C'est la sortie produit de FasoPulse : des pourcentages par position, jamais
une vue par commentaire ou par auteur.

Deux façons d'agréger les prédictions d'un article :

- :class:`Distribution` (« CC », *classify and count*) : on compte la position
  la plus probable de chaque commentaire. Simple, mais une classe rarement
  majoritaire (le neutre) disparaît presque des pourcentages ;
- :class:`SoftDistribution` (« PCC », *probabilistic classify and count*) : on
  additionne les probabilités. **Méthode officielle depuis le 2026-11-13**
  (``docs/DECISIONS.md``) : sur le test gelé, l'erreur de distribution du
  modèle v1 passe de 23,7 à 14,1 points sans réentraînement.

Les deux exposent ``proportions`` et ``percentages`` (plus fort reste, somme
exactement 100) : :func:`distribution_error` accepte l'une ou l'autre.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from .schema import POSITIONS, Position, _enum


class EmptyDistributionError(ValueError):
    """Aucun commentaire dans les positions retenues : pourcentages indéfinis."""


def _check_among(among: Sequence[Position | str]) -> tuple[Position, ...]:
    labels = tuple(_enum(Position, p, "among") for p in among)
    if not labels:
        raise ValueError("among : au moins une position")
    if len(set(labels)) != len(labels):
        raise ValueError("among : positions en double")
    return tuple(p for p in POSITIONS if p in labels)  # ordre canonique


@dataclass(frozen=True)
class Distribution:
    """Effectifs par position (toutes les positions présentes, zéros compris)."""

    counts: Mapping[Position, int]

    @property
    def total(self) -> int:
        """Nombre total de commentaires comptés, toutes positions confondues."""
        return sum(self.counts.values())

    def proportions(self, among: Sequence[Position | str] = POSITIONS) -> dict[Position, float]:
        """Proportions (0-1) sur les positions ``among`` ; ex. exclure ``HORS_SUJET``."""
        labels = _check_among(among)
        denom = sum(self.counts[p] for p in labels)
        if denom == 0:
            raise EmptyDistributionError("aucun commentaire dans les positions retenues")
        return {p: self.counts[p] / denom for p in labels}

    def percentages(self, among: Sequence[Position | str] = POSITIONS, decimals: int = 1) -> dict[Position, float]:
        """Pourcentages arrondis dont la somme vaut exactement 100.

        Méthode du plus fort reste, en arithmétique entière ; départage des
        restes égaux dans l'ordre canonique des positions.
        """
        if decimals < 0:
            raise ValueError("decimals : doit être ≥ 0")
        labels = _check_among(among)
        denom = sum(self.counts[p] for p in labels)
        if denom == 0:
            raise EmptyDistributionError("aucun commentaire dans les positions retenues")
        units = 100 * 10**decimals
        quotients: dict[Position, int] = {}
        remainders: dict[Position, int] = {}
        for p in labels:
            quotients[p], remainders[p] = divmod(self.counts[p] * units, denom)
        missing = units - sum(quotients.values())
        ranked = sorted(labels, key=lambda p: (-remainders[p], POSITIONS.index(p)))
        for p in ranked[:missing]:
            quotients[p] += 1
        return {p: quotients[p] / 10**decimals for p in labels}

    def to_dict(self, among: Sequence[Position | str] = POSITIONS, decimals: int = 1) -> dict[str, Any]:
        """Forme JSON : ``total``, ``counts`` et ``percentages`` (``None`` si vide)."""
        labels = _check_among(among)
        try:
            pct: dict[str, float] | None = {
                p.value: v for p, v in self.percentages(labels, decimals).items()
            }
        except EmptyDistributionError:
            pct = None
        return {
            "total": sum(self.counts[p] for p in labels),
            "counts": {p.value: self.counts[p] for p in labels},
            "percentages": pct,
        }


def distribution(positions: Iterable[Position | str]) -> Distribution:
    """Compte les positions (valeurs ``Position`` ou chaînes ``"favorable"``…)."""
    counts = {p: 0 for p in POSITIONS}
    for value in positions:
        counts[_enum(Position, value, "position")] += 1
    return Distribution(counts)


@dataclass(frozen=True)
class SoftDistribution:
    """Masses de probabilité par position : somme, sur les commentaires, de leurs probabilités (PCC)."""

    masses: Mapping[Position, float]
    n: int  # nombre de commentaires agrégés

    @property
    def total(self) -> int:
        """Nombre de commentaires agrégés (somme des masses = ``n``)."""
        return self.n

    def proportions(self, among: Sequence[Position | str] = POSITIONS) -> dict[Position, float]:
        """Proportions (0-1) sur ``among``, renormalisées (ex. sans ``HORS_SUJET``)."""
        labels = _check_among(among)
        denom = sum(self.masses[p] for p in labels)
        if self.n == 0 or denom <= 0.0:
            raise EmptyDistributionError("aucune masse de probabilité dans les positions retenues")
        return {p: self.masses[p] / denom for p in labels}

    def percentages(self, among: Sequence[Position | str] = POSITIONS, decimals: int = 1) -> dict[Position, float]:
        """Pourcentages arrondis dont la somme vaut exactement 100 (plus fort reste, comme :class:`Distribution`)."""
        if decimals < 0:
            raise ValueError("decimals : doit être ≥ 0")
        props = self.proportions(among)
        units = 100 * 10**decimals
        exact = {p: v * units for p, v in props.items()}
        quotients = {p: int(v) for p, v in exact.items()}
        missing = units - sum(quotients.values())
        ranked = sorted(props, key=lambda p: (-(exact[p] - quotients[p]), POSITIONS.index(p)))
        for p in ranked[:missing]:
            quotients[p] += 1
        return {p: quotients[p] / 10**decimals for p in props}


def soft_distribution(probas: Iterable[Mapping[Position | str, float]]) -> SoftDistribution:
    """Additionne des probabilités par commentaire (clés : les 4 positions, somme 1 à 1e-6 près)."""
    masses = {p: 0.0 for p in POSITIONS}
    n = 0
    for row in probas:
        valeurs = {_enum(Position, k, "probas"): float(v) for k, v in row.items()}
        if set(valeurs) != set(POSITIONS):
            raise ValueError("probas : une probabilité par position attendue")
        if any(not 0.0 <= v <= 1.0 for v in valeurs.values()):
            raise ValueError("probas : valeurs attendues dans [0, 1]")
        somme = sum(valeurs.values())
        if abs(somme - 1.0) > 1e-6:
            raise ValueError("probas : la somme doit valoir 1")
        for p, v in valeurs.items():
            masses[p] += v / somme
        n += 1
    return SoftDistribution(masses, n)


@dataclass(frozen=True)
class DistributionError:
    """Écart prédit − référence, en points de pourcentage."""

    per_label: Mapping[Position, float]  # écart absolu par position
    mae: float  # moyenne des écarts absolus
    max_abs: float  # écart maximal


def distribution_error(
    predicted: Distribution | SoftDistribution,
    reference: Distribution | SoftDistribution,
    among: Sequence[Position | str] = POSITIONS,
) -> DistributionError:
    """Erreur de distribution d'un post (non arrondie), en points de pourcentage."""
    labels = _check_among(among)
    pred = predicted.proportions(labels)
    ref = reference.proportions(labels)
    gaps = {p: abs(pred[p] - ref[p]) * 100 for p in labels}
    return DistributionError(gaps, sum(gaps.values()) / len(gaps), max(gaps.values()))
