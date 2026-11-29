# Inventaire des données brutes

État au 2026-10-24. Ces fichiers sont des **copies** de corpus existants,
stockées dans `data/raw/` et **jamais versionnées** (voir `.gitignore`).

| Fichier | Source | SHA-256 | Articles | Commentaires | Plage de dates |
|---|---|---|---|---|---|
| `articles_and_comments_D1.json` | `NLP/articles_and_comments.json` | `eb5256fd609b715ea9cad302c4fd4bda262383d6f941dafbb5312e8ec611747a` | 1 654 | 7 463 (7 348 uniques) | 2005-03-18 → 2024-12-28 |
| `articles_commentaires_D3.json` | `NLP/articles_commentaires_final.json` | `564274719e9c2e93aac606beeef95762452b4c4dc75cee495075c8868d3d01e9` | 31 | 3 318 (3 237 uniques) | 2012-02-02 → 2018-06-14 |
| `article_urls_D9.json` | `NLP/articles.json` | `00d353be9945eb19d66dfb04bff6c6dfbdb3e95c26620ceddbd2f6f05272134b` | 142 209 entrées (142 176 URL uniques) | 0 | non applicable |

La plage de dates est celle des **commentaires** : les dates d'article sont
nulles (voir limites).

## Contenu

- **D1** : articles complets (titre, résumé, texte) et commentaires associés.
  Couverture large, commentaires peu nombreux par article (médiane 1).
- **D3** : articles denses (16 sur 31 ont au moins 100 commentaires),
  textes longs (médiane ≈ 5 300 caractères). Corpus de référence pour
  l'analyse d'opinion par article.
- **D9** : liste d'URL d'articles, sans contenu ni commentaire. Sert de file
  de collecte.

## Limites connues

1. **Aucun champ parent / réponse** dans D1 et D3 : les commentaires sont plats,
   les fils de discussion ne peuvent pas être reconstitués. L'entrée modèle v2
   (titre + parent + commentaire) n'est donc pas réalisable avec ces données.
2. **Dates d'articles nulles** : 1 654/1 654 pour D1, 31/31 pour D3. Toute
   analyse temporelle doit s'appuyer sur les dates de commentaires.
3. **D1** : 749 articles sans aucun commentaire, 76 articles sans texte
   exploitable, 115 doublons internes (URL + auteur + texte).
4. **D3** : 81 doublons internes (URL + auteur + texte).
5. **D9** : 33 doublons d'URL ; 140 522 URL n'ont aucun contenu collecté
   (98,8 % de la liste).
6. **Données personnelles** : D1 et D3 contiennent des noms d'auteurs et des
   adresses e-mail dans les textes. Ils ne doivent jamais être versionnés ni
   diffusés tels quels ; passer par `services/anonymizer`.
7. **Provenance** : lefaso.net. Aucune licence explicite n'accompagne ces
   contenus ; la redistribution reste à valider avec la source.
8. **Copies** : D1, D3 et D9 existent en plusieurs exemplaires dans
   l'arborescence d'origine ; ce dépôt n'en conserve qu'une copie de référence.

## Empreintes des archives (non versionnées)

| Fichier | SHA-256 |
|---|---|
| `archive/analyse_sentiments_result.json` | `1b044f4a5c69cfe97b4f26f6679c823b277786f37d1c2bcb6b3d0c55778d62d4` |
| `archive/analyse_sentiment_llm.json` | `e9b0e786c1d4e7c5ed7a621d8fed23d022661d8ef4dc6156190c6fdadc38be6d` |

## Conversions au schéma commun (2026-10-28)

`python -m fasopulse_collector legacy …` → `data/raw/lefaso_d1/` et `data/raw/lefaso_d3/`
(`posts.jsonl`, `comments.jsonl`, `report.json`).

| Corpus | Commentaires bruts | Doublons retirés (auteur + texte) | Commentaires convertis | Articles | Articles ≥ 100 comm. | ≥ 50 comm. |
|---|---|---|---|---|---|---|
| D1 | 7 463 | 133 (+ 1 article en double fusionné) | **7 330** | 1 653 | 0 | 15 |
| D3 | 3 318 | 81 | **3 237** | 31 | 13 | 27 |

- Les doublons sont surtout des re-publications du même texte par le même auteur (≤ 1 jour d'écart).
- D1 : 7 330 contre 7 348 « uniques » dans le tableau du haut : la normalisation (espaces, casse) et la
  fusion de l'article en double retirent 18 doublons de plus.
- Commentaires sans date : 463 (D1), 64 (D3). Hiérarchie : `flat` partout.
- Recouvrement avec la nouvelle collecte : 14 articles de D1 (mesure partielle, collecte en cours).


## Collecte 2026 (`data/raw/lefaso_20261028/`, 2026-10-28)

`crawl --rubrics all --per-rubric 100` (5 771 articles en file, 5 811 pages avec le test du 27/10 ; 0 404, 7 coupures retentées avec succès).

| Mesure | Valeur |
|---|---|
| Articles / commentaires | **5 811 / 35 030** |
| Articles sans commentaire | 2 695 |
| Hiérarchie | `nested` 3 062 articles, `flat` 2 749 |
| Commentaires dans des fils connus | 22 848, dont **7 607 réponses** (profondeur max 13) → v2 exploitable bien avant 2025 |
| Articles ≥ 100 / ≥ 50 / ≥ 30 commentaires | 33 / 134 / 278 |
| Candidats test v2 (≥ 30 commentaires et fils connus) | 180 articles, 37 rubriques |
| Rubriques | 105 (8 sans aucun commentaire) |
| Années d'articles | 2003 → 2026 (1 521 articles de 2026) |
| Avertissements | corps introuvable 382 (Titrologie, Communiqués, Nécrologie : pages sans texte, sans enjeu) ; compteur ≠ lus 11 articles |

Rubriques les plus commentées : dossiers politiques (Kaboré, CAMEG, Insurrection, Koglwéogo, Putschs, Justin Zongo),
« On en parle… », Finances publiques. Rubriques presque muettes : Société, Nécrologie, Communiqués, Titrologie.
