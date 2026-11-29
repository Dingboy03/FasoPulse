"""Étape 3 — prédicteurs de référence (baselines).

Ils donnent le socle à battre (docs/DECISIONS.md §5 : l'erreur de distribution
par article est la métrique produit). Chacun respecte le protocole
:class:`fasopulse_inference.predictor.Predictor` (contrat gelé) :
``run_id``, ``version`` et ``predict(list[ModelInput]) -> list[Prediction]``.

**Réglage sur le train uniquement** : les baselines s'ajustent par
``fit(examples_train)`` (exemples de :func:`fasopulse_training.data.load_examples`,
split train, avec ``label`` entier). Le constructeur et ``predict`` ne voient
**jamais** le split test : l'évaluation (``run.py``) mesure, elle ne sélectionne
rien (règle AGENTS n° 9).

- ``MajorityPredictor`` : prédit toujours la classe majoritaire du train
  (égalité : première du **canon** ``LABELS``, choix figé par test) ;
- ``PriorPredictor`` : probabilités = **proportions des labels du train**,
  identiques pour chaque commentaire (position = la plus probable, même
  départage). C'est la référence sans modèle de la décision du
  2026-11-13 (« barre à battre = proportions du train », ~12,5 points de
  MAE en PCC) ;
- ``RandomPredictor`` : tire chaque prédiction selon les **proportions**
  du train, avec une graine rejouée à chaque appel de ``predict`` : à
  entrées égales, deux évaluations donnent les mêmes résultats ;
- ``ZeroShotSentimentPredictor`` (extra ``[model]`` : torch/transformers,
  imports paresseux dans le constructeur) : modèle de sentiment
  ``cardiffnlp/twitter-xlm-roberta-base-sentiment`` (ou chemin local),
  correspondance positif→favorable, négatif→defavorable, neutre→neutre ;
  ``hors_sujet`` n'est **jamais** prédit (probabilités à zéro).

Conversion des labels : ``Example.label`` est un **entier** qui s'interprète
dans l'ordre canonique ``LABELS`` ; c'est ici l'unique conversion int → str.
"""
from __future__ import annotations

import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from fasopulse_inference.predictor import ModelInput, Prediction

from .metrics import LABELS

#: Correspondance du cahier des charges §5 : étiquette de sentiment → position.
SENTIMENT_TO_POSITION: dict[str, str] = {
    "positive": "favorable",
    "negative": "defavorable",
    "neutral": "neutre",
}

#: Modèle de sentiment par défaut (l'« ancienne approche » du projet, à battre).
DEFAULT_MODEL = "cardiffnlp/twitter-xlm-roberta-base-sentiment"


def sentiment_to_position(label: str) -> str:
    """Position FasoPulse associée à l'étiquette de sentiment d'un modèle zéro-shot.

    Une étiquette inconnue est traitée comme ``neutre`` : on refuse d'inventer
    une position, et ``hors_sujet`` n'est jamais prédit par cette baseline.
    """
    return SENTIMENT_TO_POSITION.get(str(label).strip().casefold(), "neutre")


def probs_from_scores(scores: Mapping[str, float]) -> dict[str, float]:
    """Probabilités sur ``LABELS`` à partir des scores d'un modèle de sentiment.

    Les étiquettes sont converties par :func:`sentiment_to_position` (une
    étiquette inconnue rejoint ``neutre``), ``hors_sujet`` reste à 0.0 —
    cette baseline ne prédit jamais le hors-sujet. Les scores sont
    renormalisés à la somme 1.0, comme l'exige le contrat ``Prediction``.
    """
    total = sum(float(v) for v in scores.values())
    if not total > 0.0:
        raise ValueError("probs_from_scores : scores attendus (somme > 0)")
    probas = {label: 0.0 for label in LABELS}
    for label, score in scores.items():
        probas[sentiment_to_position(label)] += float(score) / total
    return probas


# --------------------------------------------------------------------------- #
# Étape 3a — ajustement commun : comptes du train, conversion int → str
# --------------------------------------------------------------------------- #
def _comptes_train(examples_train: Iterable[Any]) -> Counter[str]:
    """Effectifs des labels du train, convertis en chaînes canoniques.

    ``Example.label`` est un **entier** (indice dans l'ordre canonique) ;
    la conversion unique int → str passe par ``LABELS[ex.label]``.
    """
    comptes: Counter[str] = Counter()
    for exemple in examples_train:
        try:
            label = int(exemple.label)
            comptes[LABELS[label]] += 1
        except (TypeError, ValueError, IndexError):
            raise ValueError("fit : label entier attendu (0 ≤ label < 4)") from None
    return comptes


class MajorityPredictor:
    """Prédit toujours la classe majoritaire du **train**.

    ``fit(examples_train)`` → renvoie ``self`` (chaînable). À effectif égal,
    la classe retenue est la première de l'ordre canonique ``LABELS`` (choix
    déterministe, figé par test). ``version="v1"`` : la version ne change rien
    à une prédiction par choix de classe.
    """

    def __init__(self, run_id: str = "majority") -> None:
        self.run_id = run_id
        self.version = "v1"
        self._position: str | None = None

    def fit(self, examples_train: Iterable[Any]) -> "MajorityPredictor":
        """Ajuste la classe majoritaire sur les exemples du **train**."""
        comptes = _comptes_train(examples_train)
        if not comptes:
            raise ValueError("fit : exemples d'entraînement attendus")
        meilleur = max(comptes.values())
        self._position = next(label for label in LABELS if comptes[label] == meilleur)
        return self

    def predict(self, inputs: Sequence[ModelInput]) -> list[Prediction]:
        """Une seule distribution possible : 1.0 pour la classe majoritaire."""
        if self._position is None:
            raise ValueError("predict : ajuster la baseline d'abord (fit sur le train)")
        probas = {label: (1.0 if label == self._position else 0.0) for label in LABELS}
        return [Prediction(position=self._position, probs=dict(probas)) for _ in inputs]


class PriorPredictor:
    """Référence sans modèle : probabilités = **proportions des labels du train**.

    - ``fit(examples_train)`` fixe une distribution **unique**, celle des
      effectifs du train, servie à l'identique pour chaque commentaire ;
    - ``position`` = label le plus probable de cette distribution (égalité :
      première du canon ``LABELS``, comme :class:`MajorityPredictor`) ;
    - en agrégation **PCC**, la distribution d'un article (même d'un seul
      commentaire) est donc exactement celle du train : c'est la référence
      « prior » de la décision du 2026-11-13 (``docs/DECISIONS.md``) ;
    - ``fit`` ne lit que le **train** : aucune donnée du test ne peut
      influencer les probabilités.
    """

    def __init__(self, run_id: str = "prior") -> None:
        self.run_id = run_id
        self.version = "v1"
        self._probas: dict[str, float] | None = None
        self._position: str | None = None

    def fit(self, examples_train: Iterable[Any]) -> "PriorPredictor":
        """Ajuste les proportions et la position la plus probable du **train**."""
        comptes = _comptes_train(examples_train)
        if not comptes:
            raise ValueError("fit : exemples d'entraînement attendus")
        total = sum(comptes.values())
        self._probas = {label: comptes[label] / total for label in LABELS}
        meilleur = max(comptes.values())
        self._position = next(label for label in LABELS if comptes[label] == meilleur)
        return self

    def predict(self, inputs: Sequence[ModelInput]) -> list[Prediction]:
        """La même distribution du train pour chaque commentaire."""
        if self._probas is None or self._position is None:
            raise ValueError("predict : ajuster la baseline d'abord (fit sur le train)")
        return [
            Prediction(position=self._position, probs=dict(self._probas)) for _ in inputs
        ]


class RandomPredictor:
    """Tire chaque prédiction selon les proportions **du train**.

    - ``fit(examples_train)`` fixe les probabilités (effectifs du train) ;
    - ``predict`` rejoue la graine à chaque appel : à liste d'entrées égale,
      les tirages sont identiques d'une évaluation à l'autre (reproductible
      à graine fixe, critère README §7) ;
    - ``probs`` rapporte les **proportions du train**, jamais les effectifs du
      test (aucune fuite possible : le constructeur, ``fit`` et ``predict``
      ne reçoivent aucune donnée du test).
    """

    def __init__(self, run_id: str = "random", seed: int = 2026) -> None:
        self.run_id = run_id
        self.version = "v1"
        self._seed = seed
        self._probas: dict[str, float] | None = None

    def fit(self, examples_train: Iterable[Any]) -> "RandomPredictor":
        """Ajuste les probabilités aux effectifs du **train**."""
        comptes = _comptes_train(examples_train)
        if not comptes:
            raise ValueError("fit : exemples d'entraînement attendus")
        total = sum(comptes.values())
        self._probas = {label: comptes[label] / total for label in LABELS}
        return self

    def predict(self, inputs: Sequence[ModelInput]) -> list[Prediction]:
        """Tirage reproductible à graine fixe, dans l'ordre des entrées."""
        if self._probas is None:
            raise ValueError("predict : ajuster la baseline d'abord (fit sur le train)")
        rng = random.Random(self._seed)
        positions = rng.choices(
            list(LABELS), weights=[self._probas[label] for label in LABELS], k=len(inputs)
        )
        return [Prediction(position=position, probs=dict(self._probas)) for position in positions]


class ZeroShotSentimentPredictor:
    """Ancienne approche du projet : un modèle de sentiment, sans entraînement.

    ``cardiffnlp/twitter-xlm-roberta-base-sentiment`` (ou chemin local) est
    appliqué au **commentaire seul** (``ModelInput.target``), puis converti :
    positif→favorable, négatif→defavorable, neutre→neutre ; ``hors_sujet``
    n'est jamais prédit. Imports ``torch``/``transformers`` **dans le
    constructeur** (extra ``[model]``) : importer ce module n'exige ni l'un
    ni l'autre, et ``MajorityPredictor``/``RandomPredictor`` restent purs.

    ``version="v1"`` : cette baseline n'utilise que le commentaire ; le
    contexte n'influence pas sa prédiction.
    """

    _BATCH = 32

    def __init__(self, model_name: str = DEFAULT_MODEL, run_id: str = "zeroshot-sentiment",
                 device: str = "cpu") -> None:
        self.run_id = run_id
        self.version = "v1"
        self._device = device
        try:
            import torch  # import paresseux : requis seulement ici
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "ZeroShotSentimentPredictor exige l'extra [model] : "
                "pip install -e 'services/evaluation[model]'"
            ) from exc
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(model_name)
        self._model.to(torch.device(device)).eval()

    def _labels_du_modele(self) -> list[str]:
        """Étiquettes du modèle, dictées par sa configuration (id2label)."""
        return [self._model.config.id2label[index] for index in range(self._model.config.num_labels)]

    def predict(self, inputs: Sequence[ModelInput]) -> list[Prediction]:
        """Sentiment du commentaire → position FasoPulse, par lots de 32."""
        import torch  # déjà chargé à la construction ; garantit le module local

        sorties: list[Prediction] = []
        for debut in range(0, len(inputs), self._BATCH):
            lot = [{"text": entree.target} for entree in inputs[debut:debut + self._BATCH]]
            jetons = self._tokenizer(
                [contenu for contenu in (entree["text"] for entree in lot)],
                padding=True, truncation=True, max_length=512, return_tensors="pt",
            )
            jetons = {cle: valeur.to(self._torch.device(self._device)) for cle, valeur in jetons.items()}
            with torch.inference_mode():
                logits = self._model(**jetons).logits
            scores = torch.softmax(logits, dim=-1).tolist()
            etiquettes = self._labels_du_modele()
            for ligne in scores:
                distribution = probs_from_scores(dict(zip(etiquettes, ligne)))
                indice = max(range(len(LABELS)), key=[distribution[l] for l in LABELS].__getitem__)
                sorties.append(Prediction(position=LABELS[indice], probs=distribution))
        return sorties
