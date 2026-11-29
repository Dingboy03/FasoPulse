"""Étape 5 — la ligne de commande.

    python -m fasopulse_evaluation run --model models/<run_id>
    python -m fasopulse_evaluation run --baseline majority|random|prior|zeroshot
    python -m fasopulse_evaluation agreement --annotation-dir data/annotation
    python -m fasopulse_evaluation compare data/evaluation/*/metrics.json

``run`` évalue le **split test** seul (chargé par
``fasopulse_training.data.load_examples`` : ``data["test"]``, jamais le
train, sauf pour régler les baselines sur le train uniquement) ;
``agreement`` produit un JSON **agrégé** de l'accord inter-annotateurs ;
``compare`` affiche un tableau markdown comparatif des runs d'évaluation
(colonnes PCC officielles — ``distribution_pcc`` — d'abord, puis CC —
``distribution`` — pour comparaison).

``--out`` redirige les sorties : les tests écrivent dans un dossier
temporaire, jamais sous ``data/`` réel.

Codes retour : 0 OK ; 2 entrée invalide (paramètre, fichier, schéma) ;
3 dépendance optionnelle manquante (extra ``[model]``).

Tous les messages d'erreur sont sans texte de commentaire ni nom d'auteur.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agreement import pairwise_agreement
from .run import evaluate, write_outputs

DEFAULT_ANNOTATION_DIR = Path("data/annotation")
DEFAULT_EVAL_DIR = Path("data/evaluation")
BASELINES = ("majority", "random", "prior", "zeroshot")

# Colonnes du tableau ``compare`` : les trois colonnes **PCC** (méthode
# officielle, décision du 2026-11-13) d'abord, puis les deux colonnes **CC**
# (comptage, conservées pour comparaison). Les noms sont un contrat de sortie :
# ``pcc_mae_*`` / ``cc_mae_*``.
COLONNES = (
    "run_id", "version", "n_comments", "n_articles", "accuracy", "macro_f1",
    "macro_f1_ci", "pcc_mae_all", "pcc_mae_all_ci", "pcc_mae_on_topic",
    "cc_mae_all", "cc_mae_on_topic", "ironie_f1", "toxique_f1",
)


def _charger_predictor(args: argparse.Namespace) -> tuple[object, str]:
    """Construit (predictor, version) : modèle entraîné ou baseline réglée au train.

    - ``--model <dossier>`` : :func:`fasopulse_inference.predictor.load_predictor`
      ; la version des données doit égaler celle du ``run.json`` du modèle ;
    - ``--baseline`` : ``MajorityPredictor``/``RandomPredictor``/``PriorPredictor``/
      ``ZeroShot…``, ajustés (:meth:`fit`) sur le **train** ; version des données
      par défaut « v1 ».
    """
    from fasopulse_training.data import load_examples

    if args.baseline:
        version = args.version or "v1"
        predictor = _baseline(args.baseline, getattr(args, "zeroshot_model", None))
        if hasattr(predictor, "fit"):  # majority / random apprennent sur le train ; zero-shot : rien à ajuster
            train = load_examples(args.annotation_dir, version, args.annotator, args.sep)["train"]
            predictor.fit(train)
        return predictor, version

    from fasopulse_inference.predictor import load_predictor, read_run_json

    meta = read_run_json(args.model)  # contrat vérifié avant tout import lourd
    if args.version and args.version != meta["version"]:
        raise ValueError(
            f"version : le modèle est en “{meta['version']}” ; "
            f"chargez les données avec --version {meta['version']}"
        )
    predictor = load_predictor(args.model)
    return predictor, meta["version"]


def _baseline(nom: str, zeroshot_model: str | None = None) -> object:
    """Instancie la baseline demandée ; l'extra ``[model]`` n'est requis que pour « zeroshot »."""
    from .baselines import (
        MajorityPredictor,
        PriorPredictor,
        RandomPredictor,
        ZeroShotSentimentPredictor,
    )

    if nom == "majority":
        return MajorityPredictor()
    if nom == "random":
        return RandomPredictor()
    if nom == "prior":
        return PriorPredictor()
    if nom == "zeroshot":
        # chemin local possible (évite un téléchargement) : --zeroshot-model <dossier>
        return ZeroShotSentimentPredictor(zeroshot_model) if zeroshot_model else ZeroShotSentimentPredictor()
    raise ValueError(f"baseline : attendu {' ou '.join(BASELINES)}")


def _charger_exemples_test(args: argparse.Namespace, version: str) -> list:
    """Split test du plan uniquement (fuite train impossible : rien d'autre n'est passé)."""
    from fasopulse_training.data import load_examples

    data = load_examples(args.annotation_dir, version, args.annotator, args.sep)
    return data["test"]


def _commande_run(args: argparse.Namespace) -> int:
    """Évalue et écrit ``metrics.json`` + ``report.md`` (dossier de sortie paramétrable)."""
    predictor, version = _charger_predictor(args)
    test = _charger_exemples_test(args, version)
    metrics = evaluate(
        predictor, test,
        bootstrap_n=args.bootstrap,
        seed=args.seed,
    )
    sortie = args.out or DEFAULT_EVAL_DIR / predictor.run_id
    write_outputs(metrics, sortie)
    print(f"Évaluation écrite : {sortie / 'metrics.json'} et {sortie / 'report.md'}")
    print(f"test : {metrics['n_comments']} commentaires, {metrics['n_articles']} articles")
    return 0


def _commande_agreement(args: argparse.Namespace) -> int:
    """JSON agrégé de l'accord inter-annotateurs (aucun contenu de commentaire)."""
    resultat = pairwise_agreement(args.annotation_dir)
    if args.out:
        chemin = Path(args.out)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        chemin.write_text(
            json.dumps(resultat, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Accord inter-annotateurs écrit : {chemin}")
    else:
        print(json.dumps(resultat, ensure_ascii=False, indent=2))
    return 0


def _cellule_compare(valeur: object) -> str:
    """Cellule du tableau comparatif ; « — » si non calculable."""
    if valeur is None:
        return "—"
    if isinstance(valeur, float):
        return f"{valeur:.4f}"
    if isinstance(valeur, (list, tuple)):
        return "[" + ", ".join(_cellule_compare(v) for v in valeur) + "]"
    return str(valeur)


def _aplatir_metrics(metrics: dict) -> dict:
    """Colonnes du tableau comparatif, mises à plat : PCC officielle, puis CC.

    Un ``metrics.json`` **antérieur à T12** (sans clé ``distribution_pcc``), ou
    dont un sous-bloc ``all`` / ``on_topic`` manque, laisse les cellules PCC à
    ``None`` → « — » dans le tableau (``_cellule_compare``), sans ``KeyError``.
    Les colonnes CC restent renseignées dès que ``distribution`` est présent.
    """
    pcc = metrics.get("distribution_pcc") or {}
    cc = metrics.get("distribution") or {}
    return {
        "run_id": metrics.get("run_id"),
        "version": metrics.get("version"),
        "n_comments": metrics.get("n_comments"),
        "n_articles": metrics.get("n_articles"),
        "accuracy": metrics.get("accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "macro_f1_ci": metrics.get("macro_f1_ci"),
        "pcc_mae_all": (pcc.get("all") or {}).get("mean_mae"),
        "pcc_mae_all_ci": (pcc.get("all") or {}).get("mean_mae_ci"),
        "pcc_mae_on_topic": (pcc.get("on_topic") or {}).get("mean_mae"),
        "cc_mae_all": (cc.get("all") or {}).get("mean_mae"),
        "cc_mae_on_topic": (cc.get("on_topic") or {}).get("mean_mae"),
        "ironie_f1": metrics.get("ironie_f1"),
        "toxique_f1": metrics.get("toxique_f1"),
    }


def _resoudre_chemins(candidats: list[str]) -> list[Path]:
    """Fichiers explicitement donnés ; un motif (``*``) est étendu depuis le cwd.

    L'extension des jokers est nécessaire sous PowerShell, qui ne passe pas
    ``data/evaluation/*/metrics.json`` au programme.
    """
    chemins: list[Path] = []
    for candidat in candidats:
        if "*" in candidat or "?" in candidat:
            chemins.extend(sorted(Path().glob(candidat)))
        else:
            chemins.append(Path(candidat))
    if not chemins:
        raise ValueError("compare : au moins un fichier metrics.json attendu")
    for chemin in chemins:
        if not chemin.is_file():
            raise FileNotFoundError(f"{chemin} : metrics.json attendu")
    return chemins


def _commande_compare(args: argparse.Namespace) -> int:
    """Tableau markdown comparatif des ``metrics.json`` passés en argument."""
    chemins = _resoudre_chemins(args.paths)
    lignes = ["| " + " | ".join(COLONNES) + " |",
              "|---|" + "---|" * (len(COLONNES) - 1)]
    for chemin in chemins:
        metrics = json.loads(Path(chemin).read_text(encoding="utf-8"))
        plat = _aplatir_metrics(dict(metrics))
        lignes.append(
            "| " + " | ".join(_cellule_compare(plat[champ]) for champ in COLONNES) + " |"
        )
    tableau = "\n".join(lignes) + "\n"
    if args.out:
        chemin = Path(args.out)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        chemin.write_text(tableau, encoding="utf-8")
        print(f"Tableau comparatif écrit : {chemin}")
    else:
        print(tableau, end="")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fasopulse-evaluation",
        description="Évaluation FasoPulse : métriques, kappa, baselines (test gelé uniquement)",
    )
    sous = parser.add_subparsers(dest="commande", required=True)

    run = sous.add_parser("run", help="évalue un modèle ou une baseline sur le split test")
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument("--model", type=Path, metavar="DOSSIER",
                        help="dossier du modèle (models/<run_id>)")
    source.add_argument("--baseline", choices=BASELINES,
                        help="baseline de référence (réglée sur le train uniquement) : "
                             "majority, random, prior (proportions du train) ou zeroshot")
    run.add_argument("--zeroshot-model", default=None, metavar="NOM_OU_DOSSIER",
                     help="modèle de sentiment pour « --baseline zeroshot » : nom Hugging Face ou dossier local "
                          "(défaut : cardiffnlp/twitter-xlm-roberta-base-sentiment)")
    run.add_argument("--annotation-dir", type=Path, default=DEFAULT_ANNOTATION_DIR,
                     help="dossier du plan et des annotations (défaut : data/annotation)")
    run.add_argument("--version", choices=("v1", "v2"), default=None,
                     help="version des entrées ; défaut : celle du modèle, ou « v1 » pour une baseline")
    run.add_argument("--annotator", default=None, help="ne garder qu'un annotateur")
    run.add_argument("--sep", default=" | ", help="séparateur du contexte (défaut : «  |  »)")
    run.add_argument("--out", type=Path, default=None,
                     help="dossier de sortie (défaut : data/evaluation/<run_id>)")
    run.add_argument("--bootstrap", type=int, default=1000,
                     help="nombre de rééchantillonnages du bootstrap (défaut : 1000)")
    run.add_argument("--seed", type=int, default=2026, help="graine du bootstrap (défaut : 2026)")

    accord = sous.add_parser("agreement", help="accord inter-annotateurs (JSON agrégé)")
    accord.add_argument("--annotation-dir", type=Path, default=DEFAULT_ANNOTATION_DIR)
    accord.add_argument("--out", type=Path, default=None, help="fichier de sortie (défaut : stdout)")

    compare = sous.add_parser("compare", help="tableau markdown comparatif des métriques")
    compare.add_argument("paths", nargs="+", metavar="METRICS_JSON",
                         help="fichiers metrics.json (glob « data/evaluation/*/metrics.json » admis)")
    compare.add_argument("--out", type=Path, default=None, help="fichier de sortie (défaut : stdout)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée : renvoie un code de sortie (0 / 2 / 3)."""
    args = _build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    commandes = {
        "run": _commande_run, "agreement": _commande_agreement, "compare": _commande_compare,
    }
    try:
        return commandes[args.commande](args)
    except ImportError as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 3
    except (OSError, ValueError, KeyError) as exc:
        print(f"erreur : {exc}", file=sys.stderr)
        return 2
