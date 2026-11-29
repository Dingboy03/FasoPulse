"""Étape 2 — fine-tuning (T2) : entraîner, choisir le meilleur epoch, sauvegarder.

Ce module n'est chargé que par les commandes ``train``/``curve`` de
``cli.py`` : il n'importe **jamais** torch, transformers ni numpy au
chargement (la commande ``describe`` et l'intégralité des tests T1
restent utilisables sans l'extra ``[train]``). Les imports lourds sont
faits paresseusement dans :func:`_imports_lourds`.

Chaîne d'entraînement, dans l'ordre de lecture :

1. **données** — :func:`fasopulse_training.data.load_examples` (T1) ; seul
   ``data["train"]`` est lu : le split ``test`` du plan, gelé, n'est
   **jamais** touché, ni pour l'entraînement, ni pour la validation, ni
   pour une statistique (c'est le périmètre de ``services/evaluation``) ;
2. **découpage** — :func:`split_train_val` (par article) sépare
   entraînement et validation ; :func:`subsample_articles` applique
   ``fraction`` à l'entraînement **seulement** (la validation reste
   constante d'un point de la courbe à l'autre, même graine) ;
3. **poids** — :func:`class_weights` sur l'entraînement final, injectés
   dans ``CrossEntropyLoss(..., weight=...)`` ;
4. **boucle** — AdamW (``lr``, ``weight_decay``) + réchauffement
   linéaire sur ``warmup_ratio`` des pas ; chaque epoch est évalué sur la
   validation (macro-F1 et exactitude codées ici, en pur Python, sans
   scikit-learn) ; **l'epoch au meilleur macro-F1 de validation** est
   celui qui est sauvegardé ;
5. **sauvegarde** — ``save_pretrained`` du modèle + tokenizer +
   ``run.json`` (contrat lu par ``services/inference-api`` et
   ``services/evaluation``) dans ``out_dir/<run_id>/``.

Sans validation (``val_ratio = 0`` ou corpus à un article), le dernier
epoch est sauvegardé et ``val_metrics`` est laissé vide : la métrique
n'est pas calculable, on ne l'invente pas (R9).

Reproductibilité : la graine est appliquée à ``random``, ``numpy`` et
``torch.manual_seed`` ; ``split_train_val``/``subsample_articles``
(tâche T1) sont déterministes à graine égale ; l'ordre des lots d'un
epoch est tiré d'un ``random.Random(seed + numéro d'epoch)``.

Périphérique : :func:`resolve_device` (fonction **pure**, testable sans
torch) résout ``TrainConfig.device`` (``auto`` → ``cuda`` si
``torch.cuda.is_available()``, sinon ``cpu``) ; le modèle, la perte
pondérée, chaque lot et l'évaluation sont déplacés sur ce périphérique.
Le périphérique **effectif** (jamais ``auto``) est recopié dans
``run.json`` (``config.device``). ``TrainConfig.fp16`` (désactivé par
défaut) active ``torch.autocast`` en float16 + ``GradScaler``,
uniquement sur CUDA ; demandé sur CPU, il lève une erreur explicite
(code 2 en CLI) plutôt que d'être ignoré en silence.

Aucun texte de commentaire ne passe dans un journal, ``run.json`` ou la
courbe : les seules écritures sont des comptes, des noms de labels, des
empreintes SHA-256, le périphérique et la config de ``TrainConfig``.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import math
import random
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterator, Sequence

from .data import (
    LABELS,
    Example,
    class_weights,
    load_examples,
    split_train_val,
    subsample_articles,
)

# --------------------------------------------------------------------------- #
# Constantes du service (noms de fichiers identiques à la tâche T1)
# --------------------------------------------------------------------------- #

#: Séparateur par défaut des parties du contexte (option ``--sep``).
DEFAULT_SEP: str = " | "

#: Nom du descripteur de run écrit à côté du modèle (contrat §5).
RUN_JSON: str = "run.json"

#: Nom du résumé de la courbe d'apprentissage écrit par :func:`curve`.
CURVE_JSON: str = "curve.json"

#: Fichiers dont l'empreinte SHA-256 du contenu figure dans ``run.json``.
PLAN_JSON: str = "plan.json"
ANNOTATIONS_JSONL: str = "annotations.jsonl"

#: Valeurs acceptées par ``TrainConfig.device`` / ``--device``.
DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")


# --------------------------------------------------------------------------- #
# Étape 0 — config du run (exactement les champs du §5)
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    """Configuration d'un entraînement, passée à :func:`train`.

    Champs et valeurs par défaut : cahier des charges §5, plus deux
    ajouts **additifs** documentés au §8 : ``device`` (périphérique,
    ``auto`` par défaut) et ``fp16`` (précision mixte CUDA, désactivée).
    Les chemins (annotation, sortie) sont des arguments de :func:`train`,
    pas des champs : chaque exécution les choisit.
    """

    #: Modèle de départ : nom HF ou chemin local déjà téléchargé.
    base_model: str = "xlm-roberta-base"
    #: Version des entrées (v1 = titre seul, v2 = titre + parent).
    version: str = "v1"
    #: Longueur maximale de la paire (contexte, cible) ; contexte tronqué en 1er.
    max_length: int = 256
    #: Nombre d'epochs.
    epochs: int = 4
    #: Taux d'apprentissage d'AdamW.
    lr: float = 2e-5
    #: Taille de lot.
    batch_size: int = 16
    #: Décroissance de L2.
    weight_decay: float = 0.01
    #: Part des pas de réchauffement linéaire.
    warmup_ratio: float = 0.1
    #: Graine (découpages T1, random, numpy, torch).
    seed: int = 2026
    #: Fraction d'articles d'entraînement conservée (courbe d'apprentissage).
    fraction: float = 1.0
    #: Part d'articles de validation (découpage par article).
    val_ratio: float = 0.1
    #: Périphérique : ``auto`` (cuda si disponible, sinon cpu), ``cpu`` ou
    #: ``cuda``. Le périphérique **résolu** est recopié dans ``run.json``
    #: (``config.device``), jamais la valeur ``auto``.
    device: str = "auto"
    #: Précision mixte float16 (``torch.autocast`` + ``GradScaler``) :
    #: réservée à CUDA, désactivée par défaut.
    fp16: bool = False


def resolve_device(demande: str, cuda_disponible: bool) -> str:
    """Résout le périphérique demandé — **fonction pure**, sans torch.

    ``auto`` → ``cuda`` si ``cuda_disponible``, sinon ``cpu`` ; ``cpu`` →
    ``cpu`` ; ``cuda`` → ``cuda`` si disponible, sinon ``ValueError``
    (la CLI la traduit en code 2, avec un message clair). Toute autre
    valeur lève aussi ``ValueError``.

    La disponibilité CUDA est passée en argument (et non lue ici) : la
    fonction reste testable sur une machine sans torch, sans GPU et sans
    import lourd. C'est :func:`train` qui fournit
    ``torch.cuda.is_available()``.
    """
    if demande == "auto":
        return "cuda" if cuda_disponible else "cpu"
    if demande == "cpu":
        return "cpu"
    if demande == "cuda":
        if cuda_disponible:
            return "cuda"
        raise ValueError(
            "périphérique « cuda » demandé mais CUDA n'est pas disponible : "
            "utilisez --device cpu ou --device auto"
        )
    raise ValueError(
        f"périphérique inconnu : {demande!r} (attendu : auto, cpu ou cuda)"
    )


# --------------------------------------------------------------------------- #
# Étape 0bis — accès unique aux données + empreintes SHA-256
# --------------------------------------------------------------------------- #
#: Indirection unique pour les données : point d'accroche des tests, qui
#: remplacent cette référence pour **prouver** que l'entraînement ne lit
#: que ``data["train"]`` (critère d'acceptation §6) et ne touche jamais au
#: split test du plan.
_load_examples: Callable[..., dict] = load_examples


def sha256_file(path: Path) -> str:
    """Empreinte SHA-256 du **contenu** d'un fichier (hexadécimal minuscule)."""
    empreinte = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for bloc in iter(lambda: handle.read(65536), b""):
            empreinte.update(bloc)
    return empreinte.hexdigest()


# --------------------------------------------------------------------------- #
# Étape 1 — préparer les listes (pur Python) : jamais le split test
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Prepared:
    """Listes prêtes pour le modèle + graine appliquée.

    ``train`` est l'ensemble **final** d'entraînement : après le
    découpage train/val puis l'application de ``fraction`` (c'est ce
    sous-ensemble que voit le modèle, et généralement ``by_label`` de
    ``run.json``). ``val`` sert au choix du meilleur epoch ; une liste
    vide est possible (``val_ratio = 0`` ou corpus à un article).
    """

    train: list[Example]
    val: list[Example]


def _comptes_par_label(examples: Sequence[Example]) -> dict[str, int]:
    """Effectifs par label dans l'ordre :data:`LABELS` (comptes, sans texte)."""
    counts = Counter(example.label for example in examples)
    return {name: counts.get(index, 0) for index, name in enumerate(LABELS)}


def prepare_examples(
    cfg: TrainConfig, annotation_dir: Path, sep: str = DEFAULT_SEP
) -> Prepared:
    """Charge et découpe les données **sans jamais toucher au split test**.

    Appelle :func:`_load_examples` (T1) et ne lit que ``data["train"]`` :

    1. :func:`split_train_val` — entraînement/validation **par article** ;
    2. :func:`subsample_articles` — ``fraction`` s'applique à
       l'entraînement seulement ; à graine égale, les sous-ensembles des
       fractions croissantes sont emboîtés (précédent point de courbe ⊂
       suivant).

    Lève ``ValueError`` si aucun exemple d'entraînement n'est disponible
    ou si la fraction serait trop petite. Une validation vide reste
    possible (``val_ratio = 0``, corpus à un article) : :func:`train`
    garde alors le dernier epoch.
    """
    data = _load_examples(Path(annotation_dir), version=cfg.version, sep=sep)
    train_full = data["train"]  # data["test"] gelé : jamais lu, jamais copié
    if not train_full:
        raise ValueError(
            f"{annotation_dir} : aucun exemple d'entraînement "
            "(plan, corpus anonymisés, annotations, articles inexploitables)"
        )
    train_part, val_part = split_train_val(
        train_full, val_ratio=cfg.val_ratio, seed=cfg.seed
    )
    train_final = subsample_articles(train_part, fraction=cfg.fraction, seed=cfg.seed)
    if not train_final:
        raise ValueError(
            "fraction trop petite pour ce corpus : aucun article d'entraînement conservé"
        )
    return Prepared(train=train_final, val=val_part)


# --------------------------------------------------------------------------- #
# Étape 2 — identifiant de run et run.json (pur Python)
# --------------------------------------------------------------------------- #
def model_short_name(base_model: str) -> str:
    """Nom court d'un modèle : dernier segment du nom ou du chemin local.

    ``xlm-roberta-base`` → ``xlm-roberta-base`` ;
    ``/models/twitter-xlm-roberta-base`` (ou la forme séparée ``\\`` de
    Windows) → ``twitter-xlm-roberta-base``.
    """
    nom = str(base_model).replace("\\", "/").rstrip("/")
    court = Path(nom).name if nom else ""
    return court or "modele"


def format_fraction(fraction: float) -> str:
    """Fraction lisible et compacte pour le ``run_id`` (1.0 → ``1``)."""
    return format(fraction, "g")


def build_run_id(
    base_model: str, version: str, fraction: float, now: dt.datetime | None = None
) -> str:
    """``AAAAMMJJ-HHMM-<version>-<nom court>-f<fraction>`` (§5).

    ``now`` est en UTC (l'horodatage n'est pas un choix métier) ; le
    paramètre sert à figer le temps dans les tests.
    """
    maintenant = now or dt.datetime.now(dt.timezone.utc)
    horodatage = maintenant.strftime("%Y%m%d-%H%M")
    return (
        f"{horodatage}-{version}-{model_short_name(base_model)}"
        f"-f{format_fraction(fraction)}"
    )


def build_run_json(
    cfg: TrainConfig,
    run_id: str,
    prepared: Prepared,
    val_metrics: dict[str, float] | None,
    plan_sha256: str,
    annotations_sha256: str,
    sep: str = DEFAULT_SEP,
    created_at: str | None = None,
) -> dict:
    """Construit ``run.json`` en mémoire — **pur Python**, sans torch.

    Contrat de §5 (lu par ``inference-api.read_run_json`` et par
    ``services/evaluation``) : ``run_id``, ``base_model``, ``version``,
    ``labels`` (ordre :data:`LABELS`), ``context_separator`` (le ``sep``
    utilisé à l'entraînement), ``max_length``, ``config`` (TrainConfig
    sérialisé, avec le périphérique **résolu** — :func:`train` remplace
    ``auto`` par ``cpu``/``cuda`` avant l'appel), ``data`` (tailles,
    effectifs par label, SHA-256 du **contenu** de ``plan.json`` et
    ``annotations.jsonl``),
    ``val_metrics`` (macro-F1 et exactitude du **meilleur** epoch sur la
    validation ; vide si non calculable — R9), ``created_at`` ISO 8601.
    ``val_by_label`` (effectifs de validation) est un complément agrégé.
    """
    return {
        "run_id": run_id,
        "base_model": cfg.base_model,
        "version": cfg.version,
        "labels": list(LABELS),
        "context_separator": sep,
        "max_length": cfg.max_length,
        "config": dataclasses.asdict(cfg),
        "data": {
            "train": len(prepared.train),
            "val": len(prepared.val),
            "by_label": _comptes_par_label(prepared.train),
            "val_by_label": _comptes_par_label(prepared.val),
            "plan_sha256": plan_sha256,
            "annotations_sha256": annotations_sha256,
        },
        "val_metrics": dict(val_metrics or {}),
        "created_at": created_at or dt.datetime.now(dt.timezone.utc).isoformat(),
    }


def write_run_json(model_dir: Path, meta: dict) -> Path:
    """Écrit ``run.json`` dans ``model_dir`` (UTF-8, indenté)."""
    dossier = Path(model_dir)
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / RUN_JSON
    chemin.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    return chemin


# --------------------------------------------------------------------------- #
# Étape 3 — métriques de validation en pur Python (pas de scikit-learn)
# --------------------------------------------------------------------------- #
def macro_f1(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Macro-F1 « à la scikit-learn » : moyenne des F1 de chaque label.

    Les labels considérés sont l'**union** des labels vrais et prédits
    (comportement de scikit-learn sans ``labels=`` explicite). Un F1 non
    calculable (aucun vrai positif) vaut 0 ; deux listes vides donnent
    0.0. Compteurs entiers uniquement : aucun import numpy/scikit-learn,
    la moyenne est calculable à la main (tests).
    """
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return 0.0
    tp: Counter = Counter()
    fp: Counter = Counter()
    fn: Counter = Counter()
    for vrai, predit in zip(y_true, y_pred):
        if vrai == predit:
            tp[vrai] += 1
        else:
            fp[predit] += 1
            fn[vrai] += 1
    f1s = [
        (2 * tp[label] / (2 * tp[label] + fp[label] + fn[label]))
        if (2 * tp[label] + fp[label] + fn[label])
        else 0.0
        for label in labels
    ]
    return sum(f1s) / len(labels)


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    """Proportion d'identiques ; 0.0 sur des listes vides (non calculable)."""
    if not y_true:
        return 0.0
    corrects = sum(1 for vrai, predit in zip(y_true, y_pred) if vrai == predit)
    return corrects / len(y_true)


def est_meilleure(macro: float, champion: float | None) -> bool:
    """Règle de sélection : ce macro-F1 doit-il remplacer le champion ?

    Le premier epoch est retenu (``champion is None``) ; ensuite, un
    epoch n'est retenu que si son macro-F1 le dépasse **strictement** :
    à égalité, le premier epoch atteint reste le champion (comportement
    « premier gardé », §5). Cas particulier figé : un macro ``NaN`` n'est
    **jamais** retenu par comparaison (``nan > x`` vaut ``False``) — un
    champion ``NaN`` ne peut donc plus être battu ; en revanche, la règle
    « premier tour » (``champion is None``) s'applique telle quelle,
    même à un ``NaN``. Ce cas ne devrait jamais survenir avec les
    métriques calculées ici ; il est documenté plutôt que masqué.
    """
    return champion is None or macro > champion


# --------------------------------------------------------------------------- #
# Étape 4 — imports lourds paresseux et jetons
# --------------------------------------------------------------------------- #
def _imports_lourds():
    """Renvoie ``(torch, numpy, transformers)``, avec un message explicite.

    En cas d'``ImportError``, le message cite la commande d'installation
    ; la CLI en fait alors le code retour 3. Ces imports ne déclenchent
    aucun réseau ; en revanche, le ``from_pretrained`` qui suit peut
    télécharger un ``base_model`` absent du cache Hugging Face
    (comportement de ``transformers``, sans ``local_files_only=True``).
    Pour un run hors ligne, passer un dossier local (cf. §5 et §8).
    """
    try:
        import numpy as np
        import torch
        import transformers
    except ImportError as exc:
        raise ImportError(
            "l'entraînement exige torch, transformers et numpy : "
            "pip install -e \"services/training[train]\""
        ) from exc
    return torch, np, transformers


def tokenizer_contexts(tokenizer, examples: Sequence[Example], max_length: int):
    """Encode les exemples en paires (contexte, cible).

    ``truncation="longest_first"`` (correctif du 2026-11-09) : si la paire
    dépasse ``max_length``, c'est la partie **la plus longue** qui perd des
    tokens — le contexte dans le cas courant (titre + parent longs), le
    commentaire seulement s'il est à lui seul plus long que la limite.
    L'ancien ``only_first`` plantait sur ces commentaires très longs
    (« Sequence to truncate too short », premier run Kaggle).
    ``padding=True`` est calé sur le lot, pas sur ``max_length``.
    """
    return tokenizer(
        [example.context for example in examples],
        [example.target for example in examples],
        truncation="longest_first",
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )


def _lots(indices: Sequence[int], taille: int) -> Iterator[Sequence[int]]:
    """Découpe une suite d'index en lots consécutifs de ``taille``."""
    for debut in range(0, len(indices), taille):
        yield indices[debut : debut + taille]


def _sur_peripherique(jetons: dict, device: str) -> dict:
    """Déplace tous les tenseurs d'un lot tokenisé sur ``device``.

    Le tokenizer renvoie un ``BatchEncoding`` (dict de tenseurs) : chaque
    valeur est déplacée, sinon le modèle (sur ``device``) refuserait le lot
    (ou PyTorch le déplacerait silencieusement, plus lentement).
    """
    return {cle: valeur.to(device) for cle, valeur in jetons.items()}


def _creer_scaler(torch, actif: bool):
    """``GradScaler`` de la précision mixte — inactif si ``actif`` est faux.

    Un scaler désactivé est un passe-plat (``scale``/``step``/``update``
    sans effet numérique) : la boucle reste identique sur CPU et sur CUDA.
    L'API ``torch.amp.GradScaler`` (torch ≥ 2.3) est préférée ;
    ``torch.cuda.amp.GradScaler`` sert de repli pour les versions
    antérieures (extra ``[train]`` : ``torch>=2.1``).
    """
    amp = getattr(torch, "amp", None)
    if amp is not None and hasattr(amp, "GradScaler"):
        try:
            return amp.GradScaler("cuda", enabled=actif)
        except TypeError:  # signature antérieure : repli ci-dessous
            pass
    return torch.cuda.amp.GradScaler(enabled=actif)


# --------------------------------------------------------------------------- #
# Étape 5 — entraînement proprement dit
# --------------------------------------------------------------------------- #
def train(
    cfg: TrainConfig,
    annotation_dir: Path,
    out_dir: Path,
    sep: str = DEFAULT_SEP,
    now: dt.datetime | None = None,
) -> Path:
    """Fine-tune ``cfg.base_model`` et sauvegarde le modèle + ``run.json``.

    Signature du cahier des charges §5 : ``train(cfg, annotation_dir,
    out_dir) -> Path``. ``sep`` et ``now`` sont deux options documentées
    : le séparateur du contexte (celui de ``load_examples``, recopié dans
    ``run.json``) et l'horodatage, figeable pour les tests.

    Étapes (cf. docstring du module) : résolution du périphérique
    (:func:`resolve_device`, avant toute lecture de données), préparations
    sans torch (:func:`prepare_examples`), graine appliquée, tokenizer +
    ``AutoModelForSequenceClassification(num_labels=4)`` déplacé sur le
    périphérique, perte pondérée par :func:`class_weights` (poids sur le
    même périphérique), AdamW + réchauffement linéaire, ``autocast``/
    ``GradScaler`` si ``fp16`` sur CUDA, meilleur epoch sur le **macro-F1
    de validation**, sauvegarde ``save_pretrained`` + ``run.json`` dans
    ``out_dir/<run_id>/`` (``config.device`` = périphérique effectif).

    Renvoie le dossier du run. Lève ``ImportError`` (extra ``[train]``
    manquant), ``ValueError`` (entrée invalide), ``OSError`` (dossier ou
    fichier d'annotation illisible). Aucun objectif sur le split test,
    qui n'est jamais lu (§1, §7).
    """
    torch, np, transformers = _imports_lourds()

    annotation_dir = Path(annotation_dir)
    out_dir = Path(out_dir)

    # §0 — périphérique : résolu **avant** toute lecture de données (un
    # « cuda » absent échoue proprement, code 2, sans toucher aux fichiers).
    # ``auto`` n'est jamais écrit : run.json reçoit le périphérique effectif.
    device = resolve_device(cfg.device, bool(torch.cuda.is_available()))
    if cfg.fp16 and device != "cuda":
        raise ValueError(
            "--fp16 exige cuda : la précision mixte float16 n'est pas "
            "utilisée sur cpu (relancez sans --fp16, ou avec --device cuda)"
        )
    cfg = replace(cfg, device=device)

    # §a — données : seul data["train"] est lu (jamais data["test"], gelé).
    prepared = prepare_examples(cfg, annotation_dir, sep=sep)
    plan_sha256 = sha256_file(annotation_dir / PLAN_JSON)
    annotations_sha256 = sha256_file(annotation_dir / ANNOTATIONS_JSONL)
    if not prepared.val:
        print(
            "avertissement : validation vide (val_ratio à 0 ou corpus à un "
            "article) — le dernier epoch sera gardé, val_metrics sera vide"
        )

    # §b — reproductibilité : la même graine concerne random, numpy, torch.
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)

    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg.base_model)
    model = transformers.AutoModelForSequenceClassification.from_pretrained(
        cfg.base_model, num_labels=len(LABELS)
    )
    model.to(device)

    # Poids de classe sur le même périphérique que les logits (sinon
    # CrossEntropyLoss lève une erreur de périphérique sur CUDA).
    critere = torch.nn.CrossEntropyLoss(
        weight=torch.tensor(
            class_weights(prepared.train), dtype=torch.float32, device=device
        )
    )

    # §0bis — précision mixte : uniquement sur CUDA (vérifié ci-dessus).
    utiliser_fp16 = bool(cfg.fp16 and device == "cuda")
    scaler = _creer_scaler(torch, utiliser_fp16)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    pas_par_epoch = math.ceil(len(prepared.train) / cfg.batch_size)
    total_pas = cfg.epochs * pas_par_epoch
    pas_rechauffement = max(1, int(round(cfg.warmup_ratio * total_pas)))

    def taux_lr(pas: int) -> float:
        """Réchauffement linéaire, puis décroissance linéaire jusqu'au dernier pas."""
        if pas < pas_rechauffement:
            return (pas + 1) / pas_rechauffement
        restants = max(1, total_pas - pas_rechauffement)
        return max(0.0, (restants - (pas - pas_rechauffement)) / restants)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, taux_lr)

    print(f"périphérique : {device}" + (" — fp16 (autocast)" if utiliser_fp16 else ""))
    print(f"données : {len(prepared.train)} exemples d'entraînement, "
          f"{len(prepared.val)} de validation ; {pas_par_epoch} pas/epoch")

    meilleur: tuple[float, float, int, dict] | None = (
        None  # (macro_f1, exactitude, epoch, état du modèle)
    )

    for epoch in range(1, cfg.epochs + 1):
        # §c — un epoch d'entraînement (ordres de lots reproductibles).
        rng_epoch = random.Random(cfg.seed + epoch)
        ordre = list(range(len(prepared.train)))
        rng_epoch.shuffle(ordre)

        model.train()
        for lot in _lots(ordre, cfg.batch_size):
            lot_exemples = [prepared.train[i] for i in lot]
            jetons = tokenizer_contexts(tokenizer, lot_exemples, cfg.max_length)
            jetons = _sur_peripherique(jetons, device)
            labels_lot = torch.tensor(
                [exemple.label for exemple in lot_exemples],
                dtype=torch.long,
                device=device,
            )
            # Précision mixte (fp16) : autocast ne change rien hors CUDA,
            # où il est désactivé (``enabled=False``).
            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=utiliser_fp16
            ):
                logits = model(**jetons).logits
                perte = critere(logits, labels_lot)
            scaler.scale(perte).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        # §d — évaluer sur la VALIDATION uniquement (jamais le test).
        macro, exactitude = _evaluer(
            torch, model, tokenizer, prepared.val, cfg, device=device
        )
        if prepared.val:
            print(
                f"epoch {epoch}/{cfg.epochs} — macro_f1 {macro:.4f}, "
                f"exactitude {exactitude:.4f}"
            )
            # (Règle de sélection figée dans :func:`est_meilleure` :
            # strictement supérieur, premier gardé à égalité.)
            champion = meilleur[0] if meilleur is not None else None
            if est_meilleure(macro, champion):
                état = {
                    cle: valeur.detach().clone()
                    for cle, valeur in model.state_dict().items()
                }
                meilleur = (macro, exactitude, epoch, état)
        else:
            print(f"epoch {epoch}/{cfg.epochs} — validation vide : rien à mesurer")

    # §e — recharger le meilleur epoch (macro-F1 de validation, premier en cas d'égalité).
    if meilleur is not None:
        macro, exactitude, epoch, état = meilleur
        model.load_state_dict(état)
        val_metrics = {"macro_f1": float(macro), "accuracy": float(exactitude)}
        print(
            f"meilleur epoch {epoch}/{cfg.epochs} — macro_f1 {macro:.4f}, "
            f"exactitude {exactitude:.4f} (validation)"
        )
    else:
        val_metrics = {}  # métrique non calculable : rien d'inventé (R9)

    # §f — sauvegarde : modèle, tokenizer, run.json (contrat §5).
    run_id = build_run_id(cfg.base_model, cfg.version, cfg.fraction, now)
    run_dir = out_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(run_dir)
    tokenizer.save_pretrained(run_dir)
    meta = build_run_json(
        cfg,
        run_id,
        prepared,
        val_metrics,
        plan_sha256,
        annotations_sha256,
        sep=sep,
    )
    write_run_json(run_dir, meta)
    print(f"run : {run_dir}")
    return run_dir


def _evaluer(
    torch,
    model,
    tokenizer,
    exemples: list[Example],
    cfg: TrainConfig,
    device: str = "cpu",
) -> tuple[float, float]:
    """Prédictions argmax sur ``exemples`` — mode éval, aucun gradient.

    ``torch`` est passé en argument (les imports lourds restent locaux à
    :func:`train`). ``device`` est le périphérique **résolu** par
    :func:`train` : modèle et lots doivent y être (défaut ``cpu``, utile
    aux tests). Renvoie ``(macro_f1, exactitude)``, calculées par
    :func:`macro_f1` et :func:`accuracy` (pur Python, §3) sur les
    **prédictions** du modèle. ``torch.inference_mode()`` garantit
    qu'aucun gradient n'est tracé.
    """
    predictions: list[int] = []
    with torch.inference_mode():
        model.eval()
        for lot in _lots(list(range(len(exemples))), cfg.batch_size):
            lot_exemples = [exemples[i] for i in lot]
            if not lot_exemples:
                continue
            jetons = tokenizer_contexts(tokenizer, lot_exemples, cfg.max_length)
            jetons = _sur_peripherique(jetons, device)
            logits = model(**jetons).logits
            predictions.extend(int(i) for i in logits.argmax(dim=-1).tolist())
    verites = [exemple.label for exemple in exemples]
    return macro_f1(verites, predictions), accuracy(verites, predictions)


# --------------------------------------------------------------------------- #
# Étape 6 — courbe d'apprentissage
# --------------------------------------------------------------------------- #
def curve(
    cfg: TrainConfig,
    annotation_dir: Path,
    out_dir: Path,
    fractions: Sequence[float],
    sep: str = DEFAULT_SEP,
    now: dt.datetime | None = None,
) -> Path:
    """Un :func:`train` par fraction (même graine) + ``out_dir/curve.json``.

    Chaque fraction ne change que la **taille d'entraînement** : la
    validation reste identique d'un point à l'autre (même découpage par
    article, même graine — cf. :func:`prepare_examples`). Les fractions
    sont dédoublées et triées en croissant. ``curve.json`` (agrégats
    seulement, aucun texte de commentaire) porte ``created_at``,
    ``base_model``, ``version``, ``seed`` et ``points`` : pour chaque
    point, la ``fraction``, le ``run_id`` (dossier du run, qui contient
    le ``run.json`` complet), les tailles ``train``/``val`` et
    ``val_metrics``.

    Renvoie le chemin du ``curve.json`` écrit. Chaque point est un run
    complet : ``curve --fractions 0.25 0.5 0.75 1.0`` lance quatre
    entraînements (§5).
    """
    fractions_propres = sorted({float(f) for f in fractions})
    if not fractions_propres:
        raise ValueError("fractions : au moins une valeur attendue")
    for fraction in fractions_propres:
        if not 0.0 < fraction <= 1.0:
            raise ValueError(
                f"fractions : chaque valeur doit être dans ]0, 1] (reçu {fraction})"
            )

    points = []
    for fraction in fractions_propres:
        cfg_point = replace(cfg, fraction=fraction)
        run_dir = train(cfg_point, annotation_dir, Path(out_dir), sep=sep, now=now)
        meta = json.loads((Path(run_dir) / RUN_JSON).read_text(encoding="utf-8"))
        points.append(
            {
                "fraction": fraction,
                "run_id": meta["run_id"],
                "train": meta["data"]["train"],
                "val": meta["data"]["val"],
                "val_metrics": meta.get("val_metrics", {}),
            }
        )

    courbe = {
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "base_model": cfg.base_model,
        "version": cfg.version,
        "seed": cfg.seed,
        "points": points,
    }
    chemin = Path(out_dir) / CURVE_JSON
    chemin.parent.mkdir(parents=True, exist_ok=True)
    chemin.write_text(json.dumps(courbe, ensure_ascii=False, indent=1), encoding="utf-8")

    for point in points:
        metriques = point["val_metrics"] or {}
        if metriques:
            print(
                f"fraction {point['fraction']:g} — train {point['train']} exemples, "
                f"macro_f1 {float(metriques['macro_f1']):.4f}"
            )
        else:
            print(
                f"fraction {point['fraction']:g} — train {point['train']} exemples : "
                "aucune métrique de validation"
            )
    print(f"courbe : {chemin}")
    return chemin
