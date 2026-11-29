"""Étape 3 — nettoyer les textes.

Deux familles de remplacements :

1. **Coordonnées** (commentaires *et* articles) : ``[EMAIL]``, ``[URL]``, ``[TEL]``.
2. **Pseudos de commentateurs cités dans un commentaire** : ``[PSEUDO]``.
   Mesure sur D3 (3 318 commentaires) : 14 % citent un autre commentateur du
   même article (« Merci Wendkouni, mais… »), 2 % signent de leur propre nom.
   C'est la première source de données personnelles, loin devant les e-mails.

Règles pour ``[PSEUDO]`` (dans cet ordre) — le pseudo d'un commentateur du même
post n'est masqué que s'il :
- fait au moins 3 caractères ;
- n'apparaît **pas** dans le titre ou le texte de l'article : sinon c'est
  probablement le sujet (« Kaboré », « Compaoré », « MPP ») ;
- n'est **pas** un mot courant : ni dans la liste ``COMMON_WORDS``, ni (pour un
  pseudo d'un seul mot) présent dans ≥ 1 % des articles du corpus. Sur D3, cela
  épargne « lui », « merci », « sagesse », « juste », « citoyen », « vérité »…
  qui sont des pseudos mais aussi des mots du commentaire.

Sur D3 : 367 commentaires contiennent un pseudo du fil → 194 masqués, le reste
étant des mots courants ou des noms présents dans l'article.
"""
from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from typing import Iterable

from fasopulse_common.pii import EMAIL_RE, PHONE_RE, URL_RE  # source unique, partagée avec l'export Kaggle

from .pseudonym import normalize_name

EMAIL_TAG, URL_TAG, PHONE_TAG, PSEUDO_TAG = "[EMAIL]", "[URL]", "[TEL]", "[PSEUDO]"

_TRAILING = ".,;:!?)]}»”\"'"

MIN_NAME_LENGTH = 3
COMMON_DF = 0.01  # part d'articles au-delà de laquelle un mot est « courant »
#: Le seuil de fréquence n'est fiable qu'avec assez d'articles.
MIN_POSTS_FOR_DF = 200

#: Mots courants souvent pris comme pseudos ; complétés par la fréquence documentaire.
COMMON_WORDS = frozenset("""
lui moi toi nous vous eux elle elles merci pardon bravo juste vrai vraiment sens sagesse
vérité verite réalité realite dignité dignite silence sérénité serenite paix justice honneur
citoyen citoyenne patriote peuple burkinabè burkinabé burkinabe faso burkina africain africaine
anonyme inconnu lecteur lectrice observateur observatrice internaute passant visiteur
papa maman tonton tantie frère frere soeur sœur fils fille ami amie ben bon bien mal oui non
supporter militant analyste jeune vieux sage
""".split())


def _replace_url(match: re.Match) -> str:
    url = match.group(0)
    kept = url.rstrip(_TRAILING)
    return URL_TAG + url[len(kept):]


def scrub_contacts(text: str, counts: Counter) -> str:
    """Remplace e-mails, URL et téléphones ; incrémente ``counts``."""
    text, n = EMAIL_RE.subn(EMAIL_TAG, text)   # e-mails d'abord : ils contiennent des « . »
    counts["email"] += n
    text, n = URL_RE.subn(_replace_url, text)
    counts["url"] += n
    text, n = PHONE_RE.subn(PHONE_TAG, text)
    counts["tel"] += n
    return text


@lru_cache(maxsize=8192)
def _pattern(name: str) -> re.Pattern:
    """Le nom comme mot(s) entier(s), espaces souples, sans tenir compte de la casse."""
    parts = [re.escape(p) for p in name.split()]
    return re.compile(r"(?<!\w)" + r"\s+".join(parts) + r"(?!\w)", re.IGNORECASE)


class NameMasker:
    """Masque les pseudos des commentateurs d'un post dans leurs commentaires.

    Construit une fois par corpus (fréquence des mots dans les articles), puis
    ``mask()`` est appelé commentaire par commentaire.
    """

    def __init__(self, article_texts: Iterable[str]) -> None:
        texts = [normalize_name(t) for t in article_texts]
        self.n_articles = len(texts)
        self.df: Counter = Counter()
        for t in texts:
            self.df.update(set(re.findall(r"\w+", t)))

    def is_common(self, name: str) -> bool:
        """Vrai si un pseudo d'un seul mot est un mot courant (à ne pas masquer)."""
        tokens = name.split()
        if len(tokens) == 1:
            if tokens[0] in COMMON_WORDS:
                return True
            if self.n_articles >= MIN_POSTS_FOR_DF:
                return self.df[tokens[0]] / self.n_articles >= COMMON_DF
        return False

    def maskable(self, names: Iterable[str], article_text: str) -> list[str]:
        """Pseudos du post à masquer (normalisés), du plus long au plus court."""
        article = normalize_name(article_text)
        keep = []
        for name in {normalize_name(n) for n in names if n}:
            if len(name) < MIN_NAME_LENGTH or self.is_common(name):
                continue
            if _pattern(name).search(article):
                continue
            keep.append(name)
        # le plus long d'abord : « Jean Ouédraogo » avant « Jean »
        return sorted(keep, key=lambda n: (-len(n), n))

    def mask(self, text: str, names: list[str], counts: Counter) -> str:
        """Remplace chaque nom de ``names`` par ``[PSEUDO]`` et compte les remplacements."""
        for name in names:
            text, n = _pattern(name).subn(PSEUDO_TAG, text)
            counts["pseudo"] += n
        return text
