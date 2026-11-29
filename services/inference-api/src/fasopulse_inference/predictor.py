"""Étape 1 — le prédicteur : contrat partagé (`Predictor`) et implémentations.

Contenu, dans l'ordre de lecture :

- ``Prediction`` : résultat **unitaire** d'un commentaire (position +
  probabilités + ironie/toxique). Il ne quitte jamais ce service :
  ``analyze()`` n'en expose que des agrégats ;
- ``Predictor`` : le protocole mince partagé avec ``services/evaluation``
  (contrat gelé, cf. README §3) ;
- ``FakePredictor`` : prédicteur factice déterministe, **sans aucune
  dépendance**, pour les tests et la démonstration sans modèle ;
- ``encoder_paires`` : encodage commun des paires (contexte, cible) — un
  seul appel tokenizer, même forme que ``services/training`` ;
- ``HFPredictor`` : modèle entraîné par ``services/training``
  (``models/<run_id>/``). Les imports lourds ``torch`` / ``transformers``
  se font **dans le constructeur** : importer ce module ou servir le
  ``FakePredictor`` n'exige ni l'un ni l'autre ;
- ``read_run_json`` : lecture/validateur du contrat ``run.json`` (pur
  Python, aussi utilisé par ``load_predictor``) ;
- ``load_predictor`` : ``None`` ou ``"fake"`` → ``FakePredictor``, un dossier
  → ``HFPredictor``.

Messages d'erreur : ils citent des labels ou des noms de champs, jamais le
texte d'un commentaire.
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Protocol

from fasopulse_common import POSITIONS, ModelInput, Position

#: Labels canoniques (ordre figé par le schéma ``fasopulse_common``) ; c'est
#: aussi l'ordre des indices de sortie des modèles entraînés (0..3).
LABELS: tuple[str, ...] = tuple(position.value for position in POSITIONS)

#: Nom du fichier d'accompagnement écrit par ``services/training``.
RUN_JSON: str = "run.json"

#: Poids au format sûr (safetensors), seuls acceptés par ``HFPredictor``.
POIDS_SAFETENSORS: str = "model.safetensors"


def _normaliser(texte: str) -> str:
    """Espaces réduits, casse repliée (comparaison des mots-clés)."""
    return " ".join(texte.split()).casefold()


def _valider_probas(probas: Mapping[str, float]) -> dict[str, float]:
    """Vérifie les clés (4 labels) et la somme à 1,0 ; renormalise à 1.

    Tolérance de somme ``1e-6`` : un ``softmax`` calculé en float32 (sortie
    réelle des modèles) s'écarte de 1 d'environ 1e-7, ce qui est normal et ne
    doit pas faire échouer une prédiction. Les valeurs sont ensuite divisées
    par leur somme : ``Prediction.probs`` totalise 1,0 à ``1e-12`` près, sans
    renormalisation supplémentaire chez l'appelant.
    """
    if not isinstance(probas, Mapping):
        raise ValueError("Prediction.probs : mapping attendu")
    if set(probas) != set(LABELS):
        raise ValueError("Prediction.probs : les clés doivent être exactement les quatre labels")
    valeurs: dict[str, float] = {}
    total = 0.0
    for label in LABELS:
        valeur = probas[label]
        if isinstance(valeur, bool) or not isinstance(valeur, (int, float)):
            raise ValueError("Prediction.probs : valeurs numériques attendues")
        valeur = float(valeur)
        if not 0.0 <= valeur <= 1.0:
            raise ValueError(f"Prediction.probs : « {label} » doit être dans [0, 1]")
        total += valeur
        valeurs[label] = valeur
    # Tolérance 1e-6 : un softmax float32 réel s'écarte de 1 d'environ 1e-7.
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(
            "Prediction.probs : la somme des probabilités doit valoir 1,0 (tolérance 1e-6)"
        )
    # Renormalisation unique : la somme des probabilités renvoyées vaut 1.
    return {label: valeur / total for label, valeur in valeurs.items()}


def _valider_proba(valeur: float | None, champ: str) -> float | None:
    """Probabilité auxiliaire (ironie/toxique) : ``None`` ou float dans [0, 1]."""
    if valeur is None:
        return None
    if isinstance(valeur, bool) or not isinstance(valeur, (int, float)):
        raise ValueError(f"Prediction.{champ} : nombre attendu (ou null)")
    valeur = float(valeur)
    if not 0.0 <= valeur <= 1.0:
        raise ValueError(f"Prediction.{champ} : doit être dans [0, 1]")
    return valeur


@dataclass(frozen=True)
class Prediction:
    """Résultat brut pour **un** commentaire (jamais exposé en dehors du service).

    ``probs`` doit être la distribution complète sur les quatre labels
    (somme 1,0) ; ``ironie``/``toxique`` valent ``None`` quand le modèle ne
    les prédit pas.
    """

    position: str                               # "favorable" | … | "hors_sujet"
    probs: dict[str, float]
    ironie: float | None = None
    toxique: float | None = None

    def __post_init__(self) -> None:
        try:
            position = Position(self.position).value
        except ValueError:
            raise ValueError(
                "Prediction.position : label inconnu (favorable, defavorable, neutre, hors_sujet)"
            ) from None
        object.__setattr__(self, "position", position)
        object.__setattr__(self, "probs", _valider_probas(self.probs))
        object.__setattr__(self, "ironie", _valider_proba(self.ironie, "ironie"))
        object.__setattr__(self, "toxique", _valider_proba(self.toxique, "toxique"))


class Predictor(Protocol):
    """Protocole du prédicteur, partagé avec ``services/evaluation`` (contrat gelé).

    ``predict`` renvoie les prédictions dans l'ordre de ``inputs``
    (même cardinalité) : c'est l'alignement que ``analyze()`` attend.
    """

    run_id: str
    version: str  # "v1" | "v2"

    def predict(self, inputs: list[ModelInput]) -> list[Prediction]:
        """Prédictions, dans l'ordre des entrées."""
        ...


class FakePredictor:
    """Prédicteur **factice** déterministe, sans aucune dépendance (tests, démo).

    Règles (figées par des tests) :

    - le premier mot-clé trouvé dans le **commentaire** fixe la position,
      dans cet ordre : hors_sujet → defavorable → favorable ; sinon
      « neutre ». Le contexte n'est pas consulté ;
    - probabilités constantes : 0,70 pour la position retenue, 0,10 pour les
      trois autres (somme 1,0 ; aucune prédiction « peu confiante ») ;
    - ironie 0,85 si le commentaire contient « ironique », toxique 0,90 s'il
      contient « insulte », sinon ``None`` ;
    - ``version="v2"`` est admis pour **tester la mécanique du service**
      (repli v1 sur un post plat) : le classement n'en dépend pas.

    Les mots sont des phrases d'exemple inventées, jamais des données réelles.
    """

    _ORDRE_REGLES = (
        ("hors_sujet", ("vente", "promo", "publicité", "forfait")),
        ("defavorable", ("contre", "refuse", "inacceptable", "absurde", "jamais")),
        ("favorable", ("bravo", "d'accord", "soutien", "excellent", "félicit")),
    )
    _MOT_IRONIE = "ironique"
    _MOT_TOXIQUE = "insulte"
    _P_MAIN = 0.7
    _P_AUTRE = 0.1
    _P_IRONIE = 0.85
    _P_TOXIQUE = 0.9

    def __init__(self, run_id: str = "fake", version: str = "v1") -> None:
        if version not in ("v1", "v2"):
            raise ValueError("version : attendu « v1 » ou « v2 »")
        self.run_id = run_id
        self.version = version
        self.labels: tuple[str, ...] = LABELS

    def predict(self, inputs: list[ModelInput]) -> list[Prediction]:
        """Position par mots-clés ; une prédiction par entrée, dans l'ordre."""
        sorties: list[Prediction] = []
        for entree in inputs:
            texte = _normaliser(entree.target)
            position = "neutre"
            for label, mots in self._ORDRE_REGLES:
                if any(mot in texte for mot in mots):
                    position = label
                    break
            probas = {label: self._P_MAIN if label == position else self._P_AUTRE for label in LABELS}
            sorties.append(
                Prediction(
                    position=position,
                    probs=probas,
                    ironie=self._P_IRONIE if self._MOT_IRONIE in texte else None,
                    toxique=self._P_TOXIQUE if self._MOT_TOXIQUE in texte else None,
                )
            )
        return sorties


def encoder_paires(
    tokenizer, paires: Iterable[tuple[str, str]], max_length: int
):
    """Encode des paires ``(contexte, cible)`` en un seul appel tokenizer.

    Même forme d'appel que ``services/training`` (``tokenizer_contexts``) :
    deux listes parallèles, ``truncation="longest_first"``, ``padding=True``
    calé sur le lot (pas sur ``max_length``), ``return_tensors="pt"``.

    ``longest_first`` : si la paire dépasse ``max_length``, la partie **la
    plus longue** perd des jetons en premier — le contexte dans le cas
    courant, mais un commentaire plus long à lui seul que ``max_length`` est
    lui aussi tronqué. L'ancien ``only_first`` plantait sur ces commentaires
    (« Sequence to truncate too short », premier run Kaggle).

    Fonction pure de module : aucun import lourd, testable avec un faux
    tokenizer.
    """
    # Matérialisation : un générateur ne peut être parcouru qu'une fois, or on
    # en tire deux listes parallèles (contextes puis cibles).
    paires = list(paires)
    contextes = [contexte for contexte, _ in paires]
    cibles = [cible for _, cible in paires]
    return tokenizer(
        contextes,
        cibles,
        truncation="longest_first",
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )


def _verifier_safetensors(model_dir: Path) -> None:
    """Exige ``model.safetensors`` avant tout chargement de poids.

    ``from_pretrained(..., use_safetensors=True)`` refuse les fichiers
    ``pytorch_model.bin`` (désérialisation arbitraire). Le contrôle a lieu
    ici, en pur Python, avant l'import de torch/transformers : un dossier
    incomplet produit une erreur claire (et le code 2 côté CLI) plutôt qu'une
    tentative de chargement.
    """
    if not (model_dir / POIDS_SAFETENSORS).is_file():
        raise FileNotFoundError(
            f"{POIDS_SAFETENSORS} introuvable dans le dossier du modèle : "
            "poids au format sûr (safetensors) requis"
        )


class HFPredictor:
    """Modèle entraîné par ``services/training`` : ``models/<run_id>/``.

    - lit ``run.json`` (contrat de ``services/training``, §5 du README) ;
    - exige ``model.safetensors`` (poids au format sûr) **avant** tout
      chargement, puis charge tokenizer et modèle sauvés dans le même dossier
      (``save_pretrained``) sur CPU par défaut (``device="cpu"``) ;
    - construit les paires de séquences ``(contexte, commentaire)``, le
      contexte étant ``ModelInput.context(run.json["context_separator"])``
      (titre, ou titre + parent en v2) ;
    - prédit par lots de 32 (``batch_size``) via ``encoder_paires``, avec
      ``truncation="longest_first"`` : la partie **la plus longue** perd des
      jetons en premier (le contexte dans le cas courant) ; un commentaire
      plus long à lui seul que ``max_length`` **est tronqué** ;
    - ``ironie``/``toxique`` valent ``None`` : les modèles multitâche (T7)
      viendront plus tard.
    """

    def __init__(self, model_dir: str | Path, device: str = "cpu", batch_size: int = 32) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size : doit être ≥ 1")
        self._dossier = Path(model_dir)
        # Contrôles en pur Python, dans cet ordre, AVANT tout import lourd :
        # 1) contrat run.json ; 2) présence des poids au format sûr.
        meta = read_run_json(self._dossier)
        _verifier_safetensors(self._dossier)
        self.run_id: str = meta["run_id"]
        self.version: str = meta["version"]
        self.labels: tuple[str, ...] = tuple(meta["labels"])
        self.context_separator: str = meta["context_separator"]
        self.max_length: int = meta["max_length"]
        self._batch = batch_size
        try:
            import torch  # import paresseux : requis seulement ici
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "HFPredictor exige l'extra [model] : pip install -e 'services/inference-api[model]'"
            ) from exc
        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(str(self._dossier))
        # ``use_safetensors=True`` : refuse les poids pickle (``.bin``) ; la
        # présence du fichier a déjà été vérifiée avant l'import ci-dessus.
        self._model = AutoModelForSequenceClassification.from_pretrained(
            str(self._dossier), use_safetensors=True
        )
        self._device = torch.device(device)
        self._model.to(self._device).eval()

    def predict(self, inputs: list[ModelInput]) -> list[Prediction]:
        """Prédictions dans l'ordre des entrées, par lots de ``batch_size``."""
        import torch  # déjà chargé à la construction ; garantit le module local

        sorties: list[Prediction] = []
        entrees = list(inputs)
        for debut in range(0, len(entrees), self._batch):
            lot = entrees[debut:debut + self._batch]
            paires = [(entree.context(self.context_separator), entree.target) for entree in lot]
            jetons = encoder_paires(self._tokenizer, paires, self.max_length)
            jetons = {cle: valeur.to(self._device) for cle, valeur in jetons.items()}
            with torch.inference_mode():
                logits = self._model(**jetons).logits
            # Softmax en float64 : plus précis qu'en float32. La renormalisation
            # éventuelle est faite une seule fois, dans _valider_probas.
            proba_matrix = torch.softmax(logits.double(), dim=-1).tolist()
            for ligne in proba_matrix:
                indice = max(range(len(ligne)), key=ligne.__getitem__)
                sorties.append(
                    Prediction(
                        position=self.labels[indice],
                        probs={label: float(p) for label, p in zip(self.labels, ligne)},
                    )
                )
        return sorties


def read_run_json(model_dir: str | Path) -> dict:
    """Lit et valide ``run.json`` (contrat de ``services/training``, §5).

    Pur Python : appelable sans ``torch``/``transformers`` ainsi que par
    ``load_predictor`` avant le chargement lourd. Champs exigés :
    ``run_id`` (chaîne), ``version`` (« v1 »/« v2 »), ``labels`` (les quatre
    labels dans l'ordre canonique), ``context_separator`` (chaîne) et
    ``max_length`` (entier ≥ 1).
    """
    chemin = Path(model_dir) / RUN_JSON
    try:
        brut = chemin.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(f"{RUN_JSON} introuvable dans le dossier du modèle") from exc
    try:
        meta = json.loads(brut)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{RUN_JSON} : JSON illisible") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"{RUN_JSON} : objet JSON attendu")
    for champ in ("run_id", "version", "labels", "context_separator", "max_length"):
        if champ not in meta:
            raise ValueError(f"{RUN_JSON} : champ manquant « {champ} » (contrat de services/training)")
    if not isinstance(meta["run_id"], str) or not meta["run_id"].strip():
        raise ValueError(f"{RUN_JSON} : « run_id » doit être une chaîne non vide")
    if meta["version"] not in ("v1", "v2"):
        raise ValueError(f"{RUN_JSON} : « version » doit valoir « v1 » ou « v2 »")
    if not isinstance(meta["labels"], list) or tuple(meta["labels"]) != LABELS:
        raise ValueError(
            f"{RUN_JSON} : « labels » doit lister les quatre labels dans l'ordre canonique "
            "(contrat de services/training)"
        )
    if not isinstance(meta["context_separator"], str):
        raise ValueError(f"{RUN_JSON} : « context_separator » doit être une chaîne")
    if isinstance(meta["max_length"], bool) or not isinstance(meta["max_length"], int) or meta["max_length"] <= 0:
        raise ValueError(f"{RUN_JSON} : « max_length » doit être un entier ≥ 1")
    return meta


def load_predictor(model_dir: Path | None) -> Predictor:
    """Charge un prédicteur.

    - ``None`` ou ``"fake"`` (factice, mode sans modèle) → ``FakePredictor`` ;
      **aucun** import de torch/transformers dans ce cas ;
    - un dossier ``models/<run_id>/`` → ``HFPredictor`` : ``run.json`` est
      validé d'abord, puis ``model.safetensors`` est exigé (pur Python) ;
      l'extra ``[model]`` est requis.
    """
    if model_dir is None or str(model_dir) == "fake":
        return FakePredictor()
    if not isinstance(model_dir, Path):
        model_dir = Path(model_dir)
    read_run_json(model_dir)  # contrat run.json validé avant tout import lourd
    return HFPredictor(model_dir)
