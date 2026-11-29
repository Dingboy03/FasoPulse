"""Étape 6 — les commandes.

    python -m fasopulse_annotation plan  data/anonymized/lefaso_20261028 data/anonymized/lefaso_d3 data/anonymized/lefaso_d1
    python -m fasopulse_annotation serve --annotator A1      # ouvre http://127.0.0.1:8765
    python -m fasopulse_annotation stats --annotator A1

``plan`` mémorise les dossiers sources dans ``plan.json`` : ``serve`` et ``stats``
les relisent, il n'y a rien à retaper.
"""
from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path

from .corpus import CorpusError, load_corpora
from .plan import ExtendConfig, PlanConfig, build_plan, extend_plan, load_plan, summarize, write_plan, write_extension
from .server import App, serve
from .stats import compute_stats
from .store import AnnotationStore

DEFAULT_DIR = Path("data/annotation")


def _load(args):
    plan_path = args.dir / "plan.json"
    if not plan_path.is_file():
        raise SystemExit(f"{plan_path} absent : lancer d'abord « plan »")
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    corpus = load_corpora(data["sources"])
    plan = [it for it in load_plan(data) if it.post_id in corpus.posts]
    return plan, corpus, AnnotationStore(args.dir, args.annotator)


def cmd_plan(args) -> int:
    """Sous-commande ``plan`` : tire les articles test/entraînement et écrit ``plan.json`` (gelé)."""
    corpus = load_corpora(args.sources)
    cfg = PlanConfig(n_test=args.n_test, test_min_comments=args.test_min_comments, test_comments=args.test_comments,
                     train_comments=args.train_comments, train_min_comments=args.train_min_comments,
                     train_max_comments=args.train_max_comments, seed=args.seed)
    items = build_plan(corpus, cfg)
    try:
        write_plan(args.dir / "plan.json", items, cfg, [s.as_posix() for s in args.sources], force=args.force)
    except FileExistsError as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    s = summarize(items)
    print(f"plan → {args.dir / 'plan.json'}")
    print(f"  test : {s['test']['articles']} articles, {s['test']['commentaires']} commentaires, {s['test']['rubriques']} rubriques")
    print(f"  train : {s['train']['articles']} articles, {s['train']['commentaires']} commentaires, {s['train']['rubriques']} rubriques")
    return 0


def cmd_extend(args) -> int:
    """Sous-commande ``extend`` : ajoute des articles d'entraînement sans toucher au test."""
    plan_path = args.dir / "plan.json"
    if not plan_path.is_file():
        print(f"ERREUR : {plan_path} absent : lancer d'abord « plan »", file=sys.stderr)
        return 2
    data = json.loads(plan_path.read_text(encoding="utf-8"))
    corpus = load_corpora(data["sources"])
    items = load_plan(data)
    cfg = ExtendConfig(min_comments=args.min_comments, max_comments=args.max_comments,
                       comments=args.comments, seed=args.seed)
    added = extend_plan(corpus, items, cfg)
    n = sum(i.n_comments for i in added)
    print(f"{'simulation : ' if args.dry_run else ''}+{len(added)} articles d'entraînement, {n} commentaires, "
          f"{len({i.section for i in added})} rubriques (test inchangé : {sum(i.split == 'test' for i in items)} articles)")
    if args.dry_run or not added:
        return 0
    write_extension(plan_path, added, cfg)
    print(f"plan étendu → {plan_path} (les nouveaux articles viennent après les {len(items)} existants)")
    return 0


def cmd_serve(args) -> int:
    """Sous-commande ``serve`` : lance l'interface web locale d'annotation."""
    plan, corpus, store = _load(args)
    server = serve(App(plan, corpus, store), args.port)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"annotateur {args.annotator} — {len(plan)} articles — {url}  (Ctrl+C pour arrêter, tout est déjà enregistré)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("arrêt")
    finally:
        server.server_close()
    return 0


def cmd_stats(args) -> int:
    """Sous-commande ``stats`` : affiche avancement, distribution des labels et rythme (JSON)."""
    plan, corpus, store = _load(args)
    print(json.dumps(compute_stats(plan, corpus, store), ensure_ascii=False, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée de ``python -m fasopulse_annotation`` ; renvoie le code de sortie."""
    ap = argparse.ArgumentParser(prog="fasopulse_annotation", description="Annotation des commentaires FasoPulse")
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="dossier de travail (défaut : data/annotation)")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("plan", help="choisit les articles test / entraînement (une seule fois : le test est gelé)")
    p.add_argument("sources", nargs="+", type=Path, help="dossiers anonymisés, le plus récent d'abord")
    p.add_argument("--n-test", type=int, default=10)
    p.add_argument("--test-min-comments", type=int, default=30)
    p.add_argument("--test-comments", type=int, default=500)
    p.add_argument("--train-comments", type=int, default=1000)
    p.add_argument("--train-min-comments", type=int, default=5, help="articles d'entraînement : au moins N commentaires")
    p.add_argument("--train-max-comments", type=int, default=80, help="articles d'entraînement : au plus N commentaires")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--force", action="store_true", help="refaire le plan (change le jeu de test !)")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("extend", help="ajoute à l'entraînement des articles denses (le test ne change pas)")
    p.add_argument("--min-comments", type=int, default=30)
    p.add_argument("--max-comments", type=int, default=150)
    p.add_argument("--comments", type=int, default=400, help="budget de commentaires ajoutés")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--dry-run", action="store_true", help="afficher sans modifier plan.json")
    p.set_defaults(func=cmd_extend)

    for name, func in (("serve", cmd_serve), ("stats", cmd_stats)):
        p = sub.add_parser(name)
        p.add_argument("--annotator", default="A1", help="identifiant court (A1, A2…), jamais un nom")
        if name == "serve":
            p.add_argument("--port", type=int, default=8765)
            p.add_argument("--no-browser", action="store_true")
        p.set_defaults(func=func)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except CorpusError as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
