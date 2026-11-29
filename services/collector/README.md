Collecte les articles et leurs commentaires depuis les sources publiques (lefaso.net en priorité).
Entrée : rubriques du site (page d'accueil), pages de liste par rubrique, flux RSS.
Sortie : HTML brut dans `data/raw/lefaso/html/`, puis `posts.jsonl` / `comments.jsonl` / `report.json` au schéma `libs/common` dans `data/raw/lefaso_AAAAMMJJ/`.

## Politique de collecte (non négociable)

1 requête à la fois, **≥ 3 s** entre deux requêtes (refus en dessous), UA `FasoPulse-research/0.1`, ni session ni cookie.
**Arrêt immédiat** sur 401/403/429/503 ou page de défi anti-robot ; 5 erreurs réseau consécutives → arrêt. Aucun contournement.
Le terminal n'affiche que des comptes, jamais de texte de commentaire ni d'auteur.

## Installation (Windows, depuis la racine du dépôt)

```powershell
pip install -e libs/common -e services/collector
```

## Étapes

```powershell
python -m fasopulse_collector rubrics --deep          # toutes les rubriques et sous-rubriques → data/raw/lefaso/rubrics.json
python -m fasopulse_collector probe --rubric 4        # 1 page de rubrique → data/diagnostic/ (validation du gabarit de liste)
python -m fasopulse_collector discover --rubrics all --per-rubric 300
python -m fasopulse_collector rss                     # + les 99 derniers articles
python -m fasopulse_collector fetch                   # reprise automatique : déjà téléchargés et 404 sautés
python -m fasopulse_collector parse                   # → data/raw/lefaso_AAAAMMJJ/
# ou tout d'un coup :
python -m fasopulse_collector crawl --rubrics all --per-rubric 300
```

Durée : ~3 s par requête. 300 articles × 50 rubriques ≈ 15 000 articles ≈ **12-13 h**, plus les pages de liste.
Interruption (Ctrl+C) sans risque : relancer reprend où on s'est arrêté.

## Anciens corpus D1 / D3 (`legacy.py`)

```powershell
python -m fasopulse_collector legacy data/raw/articles_commentaires_D3.json --out data/raw/lefaso_d3
python -m fasopulse_collector legacy data/raw/articles_and_comments_D1.json --out data/raw/lefaso_d1
```
Hiérarchie `flat`, date d'article et rubrique inconnues, ids de commentaire `<post_id>:L<empreinte>`,
doublons auteur + texte fusionnés (re-publications). Un article présent aussi dans la nouvelle collecte
garde le même `post_id` : préférer alors la nouvelle collecte (fils + commentaires à jour).

## Ce que fait le parseur (`parser.py`)

- rubrique : fil d'Ariane avant le titre → `section_id` (id le plus précis) et `section_path` ;
- date d'article : « Publié le … » sous le titre (présente dans le HTML, contrairement à ce que disait le diagnostic initial) ;
- corps : chapô + `.article_content` principal, légendes d'images retirées ;
- commentaires : arbre `ul#navforum` → `parent_id`, `depth` ; date avec année omise déduite de la date de collecte ;
- contrôles : compteur « Vos réactions (N) » = commentaires lus, arbre complet ; écarts → avertissements dans `report.json` ;
- hiérarchie : `nested` si une réponse imbriquée existe ou si l'article date de 2025+, sinon `flat`.

## Pages de rubrique (validé le 2026-10-27, `probe --rubric 4`)

20 articles par page (titres `h3`), encadré latéral `div.left_events` ignoré, pagination `debut_articles=20, 40, …`
lue du plus récent au plus ancien. Volume : Société ≈ 44 400 articles (2 220 pages).
Erreur réseau ponctuelle : ignorée ; 5 consécutives → arrêt.

**Compteur de commentaires dans la liste** (`wr('N', …)` à côté de chaque titre) : **non fiable**.
Mesuré sur 20 articles Politique : 15 annoncés pour 59 réels ; « 0 » rate 7 articles commentés sur 11.
Il est conservé dans la file (`listed_comments`) ; l'option `--min-comments` existe mais est déconseillée.
Stratégie retenue : tout télécharger par rubrique, lire le rendement dans `report.json`, puis augmenter le quota des rubriques productives.

## Tests

```powershell
python -m unittest discover -s services/collector/tests -t services/collector
```
HTML 100 % synthétique (`tests/fixtures.py`) ; aucun contenu réel dans git.
