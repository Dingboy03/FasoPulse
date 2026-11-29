Code partagé entre services : schéma de données, fils de discussion, entrées modèle, agrégation.
Entrée : besoins communs des services.
Sortie : bibliothèque importable `fasopulse_common`, sans état ni donnée embarquée, sans dépendance (stdlib, Python ≥ 3.10).

## Contenu

| Module | Rôle |
|---|---|
| `schema` | `Post`, `Comment`, `Annotation` ; énumérations `Source`, `Hierarchy`, `Position` ; validation stricte, `to_dict` / `from_dict` |
| `tree` | `index_by_id`, `children_of`, `group_by_post`, `compute_depths` (profondeur depuis `parent_id`), `validate_thread` |
| `inputs` | `build_input(s)` : entrées v1 (titre + commentaire) et v2 (titre + parent + commentaire) |
| `aggregate` | `distribution` → pourcentages par position (somme exacte 100, option `among` pour exclure `hors_sujet`) ; `distribution_error` (MAE et écart max, en points) |
| `jsonl` | `write_jsonl`, `read_jsonl`, `iter_jsonl` (UTF-8, erreurs localisées fichier:ligne) |

## Règles du schéma

- **Identifiants** : `post_id = "<source>:<id natif>"`, `comment_id = "<post_id>:<id natif>"`.
- **Hiérarchie** : `Post.hierarchy = nested` → `parent_id` / `depth` connus (racine : `None` / `0`) ;
  `flat` → filiation perdue, `parent_id` et `depth` à `None` partout. v2 est refusée sur un post `flat`.
- **Auteur** : `Comment.author` est brut uniquement dans `data/raw/` ; pseudonyme salé après `services/anonymizer` ;
  jamais exposé par une API.
- **Rubrique** : `Post.section_id` (id natif de la rubrique la plus précise) et `Post.section_path` (libellés depuis la racine).
- **Dates** : `created_at` normalisée (ISO 8601) si possible, `created_at_raw` garde le libellé source.
- **Labels** : `favorable`, `defavorable`, `neutre`, `hors_sujet` + `ironie`, `toxique` (booléens cumulables).
- Les messages d'erreur ne contiennent jamais le texte d'un commentaire ni un auteur.
- Corpus : `posts.jsonl`, `comments.jsonl`, `annotations.jsonl` (un objet par ligne).

## Utilisation

```bash
# tests, sans installation (depuis la racine du dépôt)
python -m unittest discover -s libs/common/tests -t libs/common
# installation éditable pour les services
pip install -e libs/common
```

```python
from fasopulse_common import Post, Comment, compute_depths, validate_thread, build_inputs, distribution

comments = compute_depths(comments)          # parent_id → depth
validate_thread(post, comments)              # lève ThreadError si incohérent
inputs = build_inputs(post, comments, "v2")  # (context_parts, target) pour le tokenizer
distribution(predicted_positions).percentages(among=["favorable", "defavorable", "neutre"])
```
