"""Étape 5 — l'audit : relire la **sortie** et chercher ce qui aurait échappé.

Indépendant du pipeline (on vérifie le résultat, pas l'intention) :
- tout ``author`` doit être ``None`` ou un pseudonyme ``auteur_<12 hexa>`` ;
- plus aucun e-mail ni téléphone détectable dans les textes ;
- aucun nom d'auteur brut **de plusieurs mots** ne doit subsister dans un
  commentaire (les pseudos d'un mot conservés volontairement, car mots
  courants ou présents dans l'article, ne sont pas comptés comme fuites).

Le résultat ne contient que des comptes. ``ok`` est faux dès qu'un compte de
fuite est non nul : la sortie ne doit alors pas être utilisée.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

from fasopulse_common import Comment, Post, group_by_post

from .pseudonym import is_pseudonym, normalize_name
from .scrub import EMAIL_RE, PHONE_RE


def audit(posts: Sequence[Post], comments: Sequence[Comment], raw_comments: Iterable[Comment] = ()) -> dict:
    """Contrôle après anonymisation : auteurs non pseudonymisés, e-mails, téléphones,
    noms de commentateurs restés dans les textes. Renvoie des comptes, jamais de texte.
    """
    bad_authors = sum(1 for c in comments if c.author is not None and not is_pseudonym(c.author))
    texts = [c.text for c in comments] + [p.title for p in posts] + [p.text or "" for p in posts]
    emails = sum(len(EMAIL_RE.findall(t)) for t in texts)
    phones = sum(len(PHONE_RE.findall(t)) for t in texts)

    names_left = 0
    raw_by_post = group_by_post(raw_comments)
    out_by_post = group_by_post(comments)
    articles = {p.post_id: normalize_name(f"{p.title}\n{p.text or ''}") for p in posts}
    for post_id, raw_thread in raw_by_post.items():
        names = {normalize_name(c.author) for c in raw_thread if c.author and not is_pseudonym(c.author)}
        multi = [n for n in names if len(n.split()) >= 2]
        if not multi:
            continue
        patterns = [re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, n.split())) + r"(?!\w)", re.I)
                    for n in multi if n not in articles.get(post_id, "")]
        for c in out_by_post.get(post_id, []):
            names_left += sum(1 for p in patterns if p.search(c.text))

    leaks = {"auteurs_non_pseudonymises": bad_authors, "emails": emails, "telephones": phones,
             "noms_multi_mots_restants": names_left}
    return {"ok": not any(leaks.values()), **leaks}
