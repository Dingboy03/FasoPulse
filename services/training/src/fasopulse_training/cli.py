"""La commande — ``describe`` (T1), ``train`` et ``curve`` (T2).

    python -m fasopulse_training describe --version v1
    python -m fasopulse_training train --base-model xlm-roberta-base --epochs 4
    python -m fasopulse_training curve --fractions 0.25 0.5 0.75 1.0

``describe`` charge les exemples de ``data/annotation/`` (plan + corpus
anonymisés + annotations) et n'affiche que des **comptes** : jamais un
texte de commentaire, jamais un auteur.

``train``/``curve`` (README §5) appellent ``fasopulse_training.train``
**paresseusement** : torch/transformers ne sont importés qu'au moment de
l'entraînement. Sans l'extra ``[train]``, l'échec est explicite (code
retour 3, message avec la commande d'installation), jamais un crash
d'import. Tous les chemins sont des arguments : les commandes se lancent
depuis la racine du dépôt, Colab ou Kaggle.

Codes retour : 0 OK ; 2 entrée invalide (plan/corpus illisible, option
hors bornes, ``--device cuda`` sans CUDA, ``--fp16`` hors CUDA, export
Kaggle refusé — ``ExportError`` comprise) ; 3 environnement
d'entraînement manquant (torch, transformers, numpy indisponibles).
``export-kaggle`` affiche les comptes du paquet **et** ce qui a été
ignoré (lignes illisibles, réponses de parent absent, éléments de plan
sans ``post_id``) : uniquement des nombres. À l'aide, ``--help`` détaille
chaque option et ses valeurs par défaut (celles de ``TrainConfig``), y
compris ``--device auto|cpu|cuda`` et ``--fp16``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import describe, load_examples
from .train import DEFAULT_SEP, DEVICES

DEFAULT_ANNOTATION_DIR = Path("data/annotation")
DEFAULT_OUT_DIR = Path("models")

#: Fractions de la courbe d'apprentissage, par défaut (§5).
DEFAULT_FRACTIONS = (0.25, 0.5, 0.75, 1.0)

#: Valeurs par défaut de ``TrainConfig`` (cahier des charges §5).
EPOCHS_DEF = 4
LEARNING_RATE_DEF = 2e-5
BATCH_SIZE_DEF = 16
MAX_LENGTH_DEF = 256
SEED_DEF = 2026
FRACTION_DEF = 1.0
VAL_RATIO_DEF = 0.1
VERSION_CHOICES = ("v1", "v2")


def _ajouter_options_entrainement(parser: argparse.ArgumentParser) -> None:
    """Options communes à ``train`` et ``curve`` (valeurs de ``TrainConfig``)."""
    parser.add_argument("--base-model", default="xlm-roberta-base",
                        help="modèle HF ou dossier local déjà présent (défaut : xlm-roberta-base)")
    parser.add_argument("--version", choices=VERSION_CHOICES, default="v1",
                        help="entrée du modèle : titre (v1) ou titre + parent (v2)")
    parser.add_argument("--annotation-dir", type=Path, default=DEFAULT_ANNOTATION_DIR,
                        help="dossier du plan et des annotations (défaut : data/annotation)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR,
                        help="dossier de sortie des runs (défaut : models)")
    parser.add_argument("--epochs", type=int, default=EPOCHS_DEF,
                        help=f"nombre d'epochs (défaut : {EPOCHS_DEF})")
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE_DEF,
                        help=f"taux d'apprentissage d'AdamW (défaut : {LEARNING_RATE_DEF})")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE_DEF,
                        help=f"taille de lot (défaut : {BATCH_SIZE_DEF})")
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH_DEF,
                        help=f"longueur maximale de la paire contexte/cible (défaut : {MAX_LENGTH_DEF})")
    parser.add_argument("--weight-decay", type=float, default=0.01,
                        help="décroissance de L2 (défaut : 0.01)")
    parser.add_argument("--warmup-ratio", type=float, default=0.1,
                        help="part des pas de réchauffement linéaire (défaut : 0.1)")
    parser.add_argument("--seed", type=int, default=SEED_DEF,
                        help=f"graine (défaut : {SEED_DEF})")
    parser.add_argument("--val-ratio", type=float, default=VAL_RATIO_DEF,
                        help=f"part d'articles de validation (défaut : {VAL_RATIO_DEF})")
    parser.add_argument("--sep", default=DEFAULT_SEP,
                        help="séparateur des parties du contexte (défaut : «  |  ») ; "
                             "recopié dans run.json")
    parser.add_argument("--device", choices=DEVICES, default="auto",
                        help="périphérique : auto (cuda si disponible, sinon cpu), "
                             "cpu ou cuda (défaut : auto) ; le périphérique résolu "
                             "est écrit dans run.json (config.device)")
    parser.add_argument("--fp16", action="store_true",
                        help="précision mixte float16 (autocast + GradScaler), "
                             "uniquement sur cuda ; désactivée par défaut")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fasopulse_training",
        description="Préparation des données et entraînement du classifieur de position FasoPulse",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    show = sub.add_parser("describe", help="comptes agrégés des exemples (aucun texte)")
    show.add_argument("--annotation-dir", type=Path, default=DEFAULT_ANNOTATION_DIR,
                      help="dossier du plan et des annotations (défaut : data/annotation)")
    show.add_argument("--version", choices=VERSION_CHOICES, default="v1",
                      help="entrée du modèle : titre (v1) ou titre + parent (v2)")
    show.add_argument("--annotator", default=None,
                      help="ne garder qu'un annotateur (défaut : accord de tous)")
    show.add_argument("--sep", default=DEFAULT_SEP,
                      help="séparateur des parties du contexte (défaut : «  |  »)")
    show.add_argument("--json", action="store_true", help="sortie JSON au lieu du résumé")

    train = sub.add_parser("train", help="fine-tuning du classifieur sur data['train'] (§5)")
    _ajouter_options_entrainement(train)
    train.add_argument("--fraction", type=float, default=FRACTION_DEF,
                       help="fraction d'articles d'entraînement conservée, dans ]0, 1] "
                            f"(défaut : {FRACTION_DEF})")

    curve = sub.add_parser("curve", help="un entraînement par fraction + curve.json (§5)")
    _ajouter_options_entrainement(curve)
    curve.add_argument("--fractions", type=float, nargs="+", default=list(DEFAULT_FRACTIONS),
                       metavar="F",
                       help="fractions d'articles d'entraînement, chacune dans ]0, 1] "
                            "(défaut : " + " ".join(str(f) for f in DEFAULT_FRACTIONS) + ") ; "
                            "la validation reste celle du val_ratio, identique pour tous les points")
    exp = sub.add_parser("export-kaggle",
                         help="paquet minimal (entraînement seul, anonymisé, réduit) pour un GPU Kaggle")
    exp.add_argument("--annotation-dir", type=Path, default=DEFAULT_ANNOTATION_DIR)
    exp.add_argument("--out", type=Path, default=Path("data/export/fasopulse_kaggle.zip"),
                     help="fichier zip produit (défaut : data/export/fasopulse_kaggle.zip, ignoré par git)")
    exp.add_argument("--repo-root", type=Path, default=Path("."), help="racine du dépôt (code copié dans le paquet)")
    return parser


def _print_report(stats: dict) -> None:
    """Résumé lisible : uniquement des comptes."""
    counts, articles = stats["counts"], stats["articles"]
    print(f"exemples : train {counts['train']} ({articles['train']} articles), "
          f"test {counts['test']} ({articles['test']} articles)")
    for split in ("train", "test"):
        labels = ", ".join(f"{name} {n}" for name, n in stats["by_label"][split].items())
        rubric = ", ".join(f"{section} {n}" for section, n in stats["by_section"][split].items())
        print(f"  {split} — labels : {labels}")
        print(f"  {split} — rubriques : {rubric or 'aucune'}")
    excluded = stats.get("excluded")
    if excluded:
        print("exclus : " + ", ".join(f"{key} {value}" for key, value in sorted(excluded.items())))


def _valider_options_entrainement(args) -> int:
    """Vérifie les bornes des options numériques AVANT tout import lourd.

    Renvoie 2 et écrit la raison sur stderr si une option est hors bornes
    ; 0 sinon. Aucune donnée n'est encore chargée : l'erreur est immédiate.
    """
    erreurs: list[str] = []
    if args.epochs < 1:
        erreurs.append("--epochs : au moins 1 attendu")
    if args.learning_rate <= 0:
        erreurs.append("--learning-rate : strictement positif attendu")
    if args.batch_size < 1:
        erreurs.append("--batch-size : au moins 1 attendu")
    if args.max_length < 1:
        erreurs.append("--max-length : au moins 1 attendu")
    if args.weight_decay < 0:
        erreurs.append("--weight-decay : positif ou nul attendu")
    if not 0.0 <= args.warmup_ratio <= 1.0:
        erreurs.append("--warmup-ratio : attendu dans [0, 1]")
    if not 0.0 <= args.val_ratio < 1.0:
        erreurs.append("--val-ratio : attendu dans [0, 1[")
    if getattr(args, "fp16", False) and args.device == "cpu":
        # ``auto`` dépend de la machine : le contrôle définitif (CUDA
        # réellement disponible) est fait dans train(), avant les données.
        erreurs.append("--fp16 : exige cuda (utilisez --device cuda ou auto)")
    if args.command == "train" and not 0.0 < args.fraction <= 1.0:
        erreurs.append("--fraction : attendu dans ]0, 1]")
    for fraction in getattr(args, "fractions", ()):
        if not 0.0 < fraction <= 1.0:
            erreurs.append(f"--fractions : chaque valeur doit être dans ]0, 1] (reçu {fraction})")
    if erreurs:
        for message in erreurs:
            print(f"ERREUR : {message}", file=sys.stderr)
        return 2
    return 0


def _config_entrainement(args):
    """``TrainConfig`` à partir des options CLI (cahier des charges §5)."""
    from .train import TrainConfig

    return TrainConfig(
        base_model=args.base_model,
        version=args.version,
        max_length=args.max_length,
        epochs=args.epochs,
        lr=args.learning_rate,
        batch_size=args.batch_size,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        # ``curve`` n'utilise pas de fraction unique : chaque point a la sienne.
        fraction=getattr(args, "fraction", FRACTION_DEF),
        val_ratio=args.val_ratio,
        device=args.device,
        fp16=args.fp16,
    )


def _lancer_entrainement(args) -> int:
    """``train``/``curve`` : validation, puis entraînement paresseux.

    Codes : 2 options hors bornes ou données invalides (plan/corpus,
    aucun exemple d'entraînement) ; 3 torch/transformers/numpy absents —
    le message cite ``pip install -e "services/training[train]"``. La
    commande n'écrit que des lectures/écritures de comptes : jamais un
    texte de commentaire.
    """
    code = _valider_options_entrainement(args)
    if code:
        return code

    from . import train as entrainement  # aucun import lourd au chargement du module

    cfg = _config_entrainement(args)
    try:
        if args.command == "train":
            entrainement.train(cfg, args.annotation_dir, args.out_dir, sep=args.sep)
        else:
            entrainement.curve(
                cfg, args.annotation_dir, args.out_dir, fractions=args.fractions, sep=args.sep
            )
    except ImportError:
        print(
            "ERREUR : l'entraînement exige torch, transformers et numpy — "
            "installez l'extra : pip install -e \"services/training[train]\"",
            file=sys.stderr,
        )
        return 3
    except (OSError, ValueError) as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée de ``python -m fasopulse_training`` ; renvoie le code de sortie."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _build_parser().parse_args(argv)

    if args.command == "describe":
        try:
            examples = load_examples(
                args.annotation_dir, version=args.version, annotator=args.annotator, sep=args.sep
            )
        except (OSError, ValueError) as exc:
            print(f"ERREUR : {exc}", file=sys.stderr)
            return 2
        stats = describe(examples)
        if args.json:
            print(json.dumps(stats, ensure_ascii=False, indent=1))
        else:
            _print_report(stats)
        return 0

    if args.command == "export-kaggle":
        from .export import ExportError, export_kaggle

        try:
            report = export_kaggle(args.annotation_dir, args.out, args.repo_root)
        except ExportError as exc:
            # Toute ExportError (audit refusé, paquet vide) : message lisible,
            # code 2, aucun fichier produit (écriture atomique).
            print(f"ERREUR : export impossible — {exc}", file=sys.stderr)
            return 2
        except (OSError, ValueError) as exc:
            print(f"ERREUR : {exc}", file=sys.stderr)
            return 2
        print(f"paquet Kaggle → {report['fichier']}")
        print(f"  {report['articles']} articles, {report['commentaires']} commentaires, "
              f"{report['annotations']} annotations (entraînement seul ; test resté sur le PC)")
        print(f"  lignes illisibles ignorées : {report['lignes_illisibles_ignorees']} "
              f"(annotations {report['lignes_illisibles_annotations']}, "
              f"articles {report['lignes_illisibles_articles']})")
        print(f"  réponses de parent absent remises à la racine : {report['parents_absents']}")
        print(f"  éléments de plan ignorés (sans post_id) : {report['plan_sans_post_id']}")
        print("  audit : OK (aucun auteur, date, URL, texte d'article, identifiant d'origine, e-mail ni téléphone)")
        print("  mode d'emploi : KAGGLE.md dans le paquet")
        return 0

    return _lancer_entrainement(args)
