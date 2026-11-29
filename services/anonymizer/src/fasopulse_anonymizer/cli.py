"""Étape 6 — la commande.

    python -m fasopulse_anonymizer data/raw/lefaso_20261027
    python -m fasopulse_anonymizer data/raw/lefaso_20261027 --out data/anonymized/lefaso_20261027

Entrée : un dossier contenant ``posts.jsonl`` et ``comments.jsonl`` (schéma commun).
Sortie (défaut ``data/anonymized/<nom du dossier>``) : mêmes fichiers anonymisés +
``report.json`` (comptes, empreinte du sel, audit). Le terminal n'affiche que des comptes.
Code retour : 0 OK ; 1 audit en échec (sortie à ne pas utiliser) ; 2 sel/entrée invalide.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fasopulse_common import Comment, Post, read_jsonl, write_jsonl

from .audit import audit
from .pipeline import anonymize_corpus
from .salt import SaltError, load_salt


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée de ``python -m fasopulse_anonymizer`` ; renvoie le code de sortie."""
    ap = argparse.ArgumentParser(prog="fasopulse_anonymizer", description="Anonymise un corpus au schéma commun")
    ap.add_argument("input", type=Path, help="dossier avec posts.jsonl et comments.jsonl")
    ap.add_argument("--out", type=Path, help="défaut : data/anonymized/<nom du dossier d'entrée>")
    ap.add_argument("--env", type=Path, default=Path(".env"), help="fichier .env contenant ANONYMIZATION_SALT")
    ap.add_argument("--reference", type=Path, action="append", default=[],
                    help="dossier(s) avec posts.jsonl dont les articles servent à repérer les mots courants "
                         "(utile si le corpus traité a moins de 200 articles ; répétable)")
    args = ap.parse_args(argv)

    try:
        salt = load_salt(args.env)
    except SaltError as exc:
        print(f"ERREUR : {exc}", file=sys.stderr)
        return 2
    src_posts, src_comments = args.input / "posts.jsonl", args.input / "comments.jsonl"
    if not src_posts.is_file() or not src_comments.is_file():
        print(f"ERREUR : {args.input} doit contenir posts.jsonl et comments.jsonl", file=sys.stderr)
        return 2
    out = args.out or Path("data/anonymized") / args.input.name
    if out.resolve() == args.input.resolve():
        print("ERREUR : la sortie doit être différente de l'entrée (l'original n'est jamais modifié)", file=sys.stderr)
        return 2

    posts, comments = read_jsonl(src_posts, Post), read_jsonl(src_comments, Comment)
    reference = []
    for ref in args.reference:
        if not (ref / "posts.jsonl").is_file():
            print(f"ERREUR : {ref} ne contient pas posts.jsonl", file=sys.stderr)
            return 2
        reference += [f"{p.title}\n{p.text or ''}" for p in read_jsonl(ref / "posts.jsonl", Post)]
    if len(posts) + len(reference) < 200:
        print(f"attention : {len(posts) + len(reference)} articles seulement ; les pseudos qui sont des mots courants "
              "seront moins bien reconnus (voir --reference)")
    new_posts, new_comments, report = anonymize_corpus(posts, comments, salt, reference)
    result = audit(new_posts, new_comments, raw_comments=comments)

    write_jsonl(out / "posts.jsonl", new_posts)
    write_jsonl(out / "comments.jsonl", new_comments)
    (out / "report.json").write_text(json.dumps({**report.to_dict(), "audit": result}, indent=1), encoding="utf-8")

    r = report.replacements
    print(f"{report.posts} posts, {report.comments} commentaires → {out}")
    print(f"auteurs distincts pseudonymisés : {report.authors_distinct} ; commentaires anonymes : {report.anonymous_comments}")
    print(f"remplacements : [EMAIL] {r['email']}, [URL] {r['url']}, [TEL] {r['tel']}, [PSEUDO] {r['pseudo']} "
          f"({report.comments_changed} commentaires modifiés)")
    print(f"empreinte du sel : {report.salt_fingerprint} (doit rester la même pour tous vos corpus)")
    if not result["ok"]:
        print(f"AUDIT EN ÉCHEC : {result} — ne pas utiliser cette sortie", file=sys.stderr)
        return 1
    print("audit : OK (aucune fuite détectée)")
    return 0
