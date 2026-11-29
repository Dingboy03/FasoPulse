"""Ligne de commande du collecteur lefaso.net.

À lancer depuis la racine du dépôt (chemins par défaut relatifs à ``data/``) :

    python -m fasopulse_collector rubrics            # liste des rubriques (1 req + 1 par rubrique avec --deep)
    python -m fasopulse_collector probe --rubric 4   # sauvegarde 1 page de rubrique pour validation du gabarit
    python -m fasopulse_collector discover --rubrics all --per-rubric 300
    python -m fasopulse_collector rss                # ajoute les 99 derniers articles
    python -m fasopulse_collector fetch --limit 500  # télécharge les articles en file (reprise automatique)
    python -m fasopulse_collector parse              # HTML → posts.jsonl / comments.jsonl + rapport
    python -m fasopulse_collector crawl --per-rubric 300   # discover + fetch + parse
    python -m fasopulse_collector legacy data/raw/articles_commentaires_D3.json --out data/raw/lefaso_d3

Le terminal n'affiche que des comptes : jamais de texte de commentaire ni d'auteur.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from fasopulse_common import write_jsonl

from .discover import ListingCrawler, parse_rss, parse_rubrics, rubric_url
from .fetch import MIN_INTERVAL_S, FetchError, HtmlStore, PoliteFetcher, Queue, StopCollection, iter_html_files
from .parser import BASE_URL, article_url, parse_article

DEFAULT_ROOT = Path("data/raw/lefaso")
RSS_URL = f"{BASE_URL}spip.php?page=backend"
#: Rubriques de service, sans articles d'actualité commentés (exclues de « all »).
SERVICE_RUBRICS = {"17"}
MAX_CONSECUTIVE_ERRORS = 5


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _eta(requests: int, interval: float) -> str:
    seconds = requests * interval
    return f"{requests} requêtes ≈ {seconds / 3600:.1f} h" if seconds >= 3600 else f"{requests} requêtes ≈ {seconds / 60:.0f} min"


def _fetcher(args) -> PoliteFetcher:
    return PoliteFetcher(min_interval=args.interval)


class TolerantFetch:
    """``get_text`` qui saute les erreurs ponctuelles ; arrêt après N erreurs consécutives."""

    def __init__(self, fetcher: PoliteFetcher, limit: int = MAX_CONSECUTIVE_ERRORS) -> None:
        self.fetcher, self.limit = fetcher, limit
        self.errors = self.consecutive = 0

    def __call__(self, url: str) -> str | None:
        try:
            text = self.fetcher.get_text(url)
        except FetchError as exc:
            self.errors += 1
            self.consecutive += 1
            print(f"  erreur ignorée : {exc}")
            if self.consecutive >= self.limit:
                raise StopCollection(f"{self.limit} erreurs réseau consécutives (dernière : {exc})") from None
            return None
        self.consecutive = 0
        return text


def _load_rubrics(root: Path) -> dict[str, str]:
    path = root / "rubrics.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


# --------------------------------------------------------------------------- #
def cmd_rubrics(args) -> int:
    """Sous-commande ``rubrics`` : liste les rubriques (``--deep`` : sous-rubriques aussi)."""
    fetcher = _fetcher(args)
    get = TolerantFetch(fetcher)
    rubrics = parse_rubrics(fetcher.get_text(BASE_URL) or "")
    if args.deep:
        print(_eta(len(rubrics), args.interval), "pour l'exploration des sous-rubriques (plus si on en trouve)")
        todo = list(rubrics)
        while todo:
            rid = todo.pop(0)
            html = get(rubric_url(rid))
            for sub, name in parse_rubrics(html or "").items():
                if sub not in rubrics:
                    rubrics[sub] = name
                    todo.append(sub)
    rubrics = dict(sorted(rubrics.items(), key=lambda x: int(x[0])))
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "rubrics.json").write_text(json.dumps(rubrics, ensure_ascii=False, indent=1), encoding="utf-8")
    for rid, name in rubrics.items():
        print(f"{rid:>5}  {name}")
    print(f"{len(rubrics)} rubriques → {args.root / 'rubrics.json'} ({fetcher.requests} requêtes, {get.errors} erreurs ignorées)")
    return 0


def cmd_probe(args) -> int:
    """Sous-commande ``probe`` : sauvegarde une page de rubrique pour diagnostic."""
    from .discover import parse_listing

    fetcher = _fetcher(args)
    url = rubric_url(args.rubric)
    html = fetcher.get_text(url)
    if html is None:
        print("404"); return 1
    out = Path("data/diagnostic") / f"rubrique_{args.rubric}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8", newline="")
    page = parse_listing(html, args.rubric, url)
    print(f"page sauvegardée : {out}")
    print(f"liens d'articles : {len(page.article_ids)}")
    counts = page.comment_counts
    print(f"compteurs de commentaires lus : {len(counts)} ; articles commentés : "
          f"{sum(1 for n in counts.values() if n)} ; total annoncé : {sum(counts.values())}")
    for aid in page.article_ids:
        print(f"    article{aid} : {counts.get(aid, '?')}")
    print(f"liens de pagination ({len(page.page_urls)}) :")
    for u in page.page_urls[:15]:
        print("   ", u)
    print(f"autres rubriques citées : {len(page.rubric_ids)}")
    return 0


def _discover(args, fetcher: PoliteFetcher) -> int:
    rubrics = _load_rubrics(args.root)
    if args.rubrics == "all":
        if not rubrics:
            print("rubrics.json absent : lancer d'abord « rubrics »", file=sys.stderr)
            return 2
        targets = [r for r in rubrics if r not in SERVICE_RUBRICS]
    else:
        targets = [r.strip() for r in args.rubrics.split(",") if r.strip()]
    queue = Queue(args.root / "queue.jsonl")
    get = TolerantFetch(fetcher)
    pages_needed = len(targets) * -(-args.per_rubric // 20)
    print(f"{len(targets)} rubriques × {args.per_rubric} articles visés ; pages de liste : {_eta(pages_needed, args.interval)}")
    for rid in targets:
        existing = queue.load()
        have = sum(1 for via in existing.values() if via == f"rubrique{rid}")
        quota = args.per_rubric - have
        if quota <= 0:
            print(f"  rubrique {rid:>4} : quota déjà atteint ({have})")
            continue
        crawler = ListingCrawler(rid, quota, args.max_pages, already=set(existing), min_comments=args.min_comments)
        found, pages, _ = crawler.run(get)
        added = queue.add(found, f"rubrique{rid}", crawler.counts)
        seen = len(crawler.counts)
        dense = sum(1 for n in crawler.counts.values() if n >= max(args.min_comments, 1))
        print(f"  rubrique {rid:>4} {rubrics.get(rid, '')[:28]:28} : +{added} articles ({pages} pages lues, "
              f"{dense}/{seen} articles vus avec ≥ {max(args.min_comments, 1)} commentaire(s))")
    return 0


def cmd_discover(args) -> int:
    """Sous-commande ``discover`` : met en file les articles des rubriques choisies."""
    return _discover(args, _fetcher(args))


def cmd_rss(args) -> int:
    """Sous-commande ``rss`` : met en file les articles du flux RSS."""
    items = parse_rss(_fetcher(args).get_text(RSS_URL) or "")
    added = Queue(args.root / "queue.jsonl").add([i.article_id for i in items], "rss")
    print(f"RSS : {len(items)} articles, {added} nouveaux en file")
    return 0


def _fetch(args, fetcher: PoliteFetcher) -> int:
    store = HtmlStore(args.root)
    todo = [aid for aid in Queue(args.root / "queue.jsonl").load()
            if not store.has(aid) and not store.is_missing(aid)]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(todo)} articles à télécharger ({_eta(len(todo), args.interval)})")
    ok = missing = errors = consecutive = 0
    for i, aid in enumerate(todo, 1):
        url = article_url(aid)
        try:
            resp = fetcher.get(url)
            consecutive = 0
        except FetchError as exc:
            errors += 1; consecutive += 1
            print(f"  erreur : {exc}")
            if consecutive >= MAX_CONSECUTIVE_ERRORS:
                print(f"{MAX_CONSECUTIVE_ERRORS} erreurs consécutives : arrêt (relancer plus tard reprend où on en est)")
                break
            continue
        if resp is None:
            missing += 1
            store.mark_missing(aid)
            continue
        store.save(aid, resp.text, url, _now())
        ok += 1
        if i % 25 == 0:
            print(f"  {i}/{len(todo)} (ok {ok}, 404 {missing}, erreurs {errors})")
    print(f"terminé : {ok} téléchargés, {missing} absents (404), {errors} erreurs")
    return 0


def cmd_fetch(args) -> int:
    """Sous-commande ``fetch`` : télécharge poliment les articles en file."""
    return _fetch(args, _fetcher(args))


def cmd_parse(args) -> int:
    """Sous-commande ``parse`` : pages HTML stockées → ``posts.jsonl`` / ``comments.jsonl``."""
    if getattr(args, "html_dir", None):
        sources = list(iter_html_files(args.html_dir))
    else:
        store = HtmlStore(args.root)
        sources = [(store.html_dir / f"article{aid}.html", store.load(aid)[1]) for aid in store.ids()]
    out = args.out or Path("data/raw") / f"lefaso_{_now():%Y%m%d}"
    posts, comments = [], []
    report = {"pages": len(sources), "erreurs_parse": 0, "hierarchy": Counter(), "warnings": Counter(),
              "rubriques": {}, "sans_commentaire": 0}
    for path, collected_at in sources:
        try:
            r = parse_article(path.read_text(encoding="utf-8"), collected_at=collected_at, url=path.stem)
        except ValueError:  # ParseError, ThreadError, SchemaError
            report["erreurs_parse"] += 1
            continue
        posts.append(r.post)
        comments.extend(r.comments)
        report["hierarchy"][r.post.hierarchy.value] += 1
        report["sans_commentaire"] += not r.comments
        for w in r.warnings:
            report["warnings"]["".join("N" if ch.isdigit() else ch for ch in w)] += 1
        key = f"{r.post.section_id} {' > '.join(r.post.section_path)}"
        stats = report["rubriques"].setdefault(key, {"articles": 0, "commentaires": 0})
        stats["articles"] += 1
        stats["commentaires"] += len(r.comments)
    write_jsonl(out / "posts.jsonl", posts)
    write_jsonl(out / "comments.jsonl", comments)
    report["articles"], report["commentaires"] = len(posts), len(comments)
    report["rubriques"] = dict(sorted(report["rubriques"].items(), key=lambda x: -x[1]["commentaires"]))
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{len(posts)} articles, {len(comments)} commentaires → {out}")
    print(f"pages illisibles : {report['erreurs_parse']} ; sans commentaire : {report['sans_commentaire']} ; "
          f"hiérarchie : {dict(report['hierarchy'])}")
    print(f"{len(report['rubriques'])} rubriques ; avertissements : {dict(report['warnings']) or 'aucun'}")
    return 0


def cmd_legacy(args) -> int:
    """Sous-commande ``legacy`` : convertit un ancien corpus D1/D3 au schéma commun."""
    from .legacy import convert_legacy

    records = json.loads(args.input.read_text(encoding="utf-8"))
    posts, comments, report = convert_legacy(records)
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out / "posts.jsonl", posts)
    write_jsonl(args.out / "comments.jsonl", comments)
    report["source"] = args.input.name
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{report['articles']} articles, {report['commentaires']} commentaires → {args.out}")
    print({k: v for k, v in report.items() if k not in ("articles", "commentaires", "source")})
    return 0


def cmd_crawl(args) -> int:
    """Sous-commande ``crawl`` : enchaîne ``discover``, ``fetch`` et ``parse``."""
    fetcher = _fetcher(args)
    code = _discover(args, fetcher)
    if code:
        return code
    _fetch(args, fetcher)
    args.html_dir = None
    return cmd_parse(args)


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    """Construit l'analyseur d'arguments de ``python -m fasopulse_collector``."""
    ap = argparse.ArgumentParser(prog="fasopulse_collector", description="Collecte polie lefaso.net")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="dossier de travail (défaut : data/raw/lefaso)")
    ap.add_argument("--interval", type=float, default=MIN_INTERVAL_S, help="secondes entre requêtes (≥ 3)")
    sub = ap.add_subparsers(dest="command", required=True)

    p = sub.add_parser("rubrics", help="liste les rubriques depuis la page d'accueil")
    p.add_argument("--deep", action="store_true", help="explore aussi chaque rubrique (sous-rubriques)")
    p.set_defaults(func=cmd_rubrics)

    p = sub.add_parser("probe", help="sauvegarde une page de rubrique dans data/diagnostic")
    p.add_argument("--rubric", required=True)
    p.set_defaults(func=cmd_probe)

    for name, func, helptext in (("discover", cmd_discover, "met en file des articles par rubrique"),
                                 ("crawl", cmd_crawl, "discover + fetch + parse")):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("--rubrics", default="all", help="« all » ou liste d'ids : 2,4,7")
        p.add_argument("--per-rubric", type=int, default=300)
        p.add_argument("--max-pages", type=int, default=200, help="pages de liste max par rubrique")
        p.add_argument("--min-comments", type=int, default=0,
                       help="DÉCONSEILLÉ : filtre sur le compteur de la liste, figé et sous-estimé "
                            "(rate ~2/3 des articles commentés)")
        if name == "crawl":
            p.add_argument("--limit", type=int, default=0)
            p.add_argument("--out", type=Path)
        p.set_defaults(func=func)

    p = sub.add_parser("rss", help="met en file les articles du flux RSS")
    p.set_defaults(func=cmd_rss)

    p = sub.add_parser("fetch", help="télécharge les articles en file")
    p.add_argument("--limit", type=int, default=0, help="0 = tout")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("parse", help="HTML stockés → JSONL au schéma commun")
    p.add_argument("--html-dir", type=Path, help="dossier de pages *.html (défaut : <root>/html)")
    p.add_argument("--out", type=Path, help="défaut : data/raw/lefaso_AAAAMMJJ")
    p.set_defaults(func=cmd_parse)

    p = sub.add_parser("legacy", help="convertit un ancien corpus D1/D3 (JSON) au schéma commun")
    p.add_argument("input", type=Path, help="ex. data/raw/articles_commentaires_D3.json")
    p.add_argument("--out", type=Path, required=True, help="ex. data/raw/lefaso_d3")
    p.set_defaults(func=cmd_legacy)
    return ap


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée de ``python -m fasopulse_collector`` ; renvoie le code de sortie."""
    args = build_parser().parse_args(argv)
    if args.interval < MIN_INTERVAL_S:
        print(f"--interval doit être ≥ {MIN_INTERVAL_S} s", file=sys.stderr)
        return 2
    try:
        return args.func(args)
    except StopCollection as exc:
        print(f"ARRÊT : {exc}. Ne pas relancer avant d'avoir compris le blocage.", file=sys.stderr)
        return 3
    except KeyboardInterrupt:
        print("interrompu : relancer reprend là où on s'est arrêté", file=sys.stderr)
        return 130
