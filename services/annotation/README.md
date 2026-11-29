Fournit le protocole et l'outil d'annotation manuelle des commentaires.
Entrée : corpus anonymisés (`data/anonymized/<corpus>/`).
Sortie : `data/annotation/plan.json` (articles test / entraînement), `annotations.jsonl`, `articles.jsonl`.

---

# Visite guidée

**Avant d'annoter : lire [`docs/guide_annotation.md`](../../docs/guide_annotation.md)** (définitions des labels, cible, cas difficiles).

## 1. Ce que fait l'outil

Une page web **locale** (rien ne sort de la machine) : l'article à gauche, ses commentaires à droite.
On choisit la position au clavier, Entrée enregistre et passe au suivant ; à la fin de l'article, Entrée passe à l'article suivant.
Fermer et revenir : on reprend au premier commentaire non annoté.

| Touche | Action |
|---|---|
| `1` `2` `3` `4` | Favorable, Défavorable, Neutre, Hors-sujet |
| `I`, `T` | cocher / décocher ironie, toxique |
| `Entrée` | enregistrer et passer au commentaire suivant (puis à l'article suivant) |
| `↑` `↓` | naviguer entre commentaires (pour corriger : sélectionner, rechoisir, Entrée) |
| `N` / `P` | article suivant / précédent |
| `C` | écrire la **cible** de l'article ; `X` : article inexploitable |
| `S` | statistiques (progression, répartition des labels, rythme, temps restant estimé) |

## 2. Lancer

```powershell
pip install -e services/annotation
# une seule fois : choisir les articles (le test est ensuite GELÉ)
python -m fasopulse_annotation plan data/anonymized/lefaso_20261028 data/anonymized/lefaso_d3 data/anonymized/lefaso_d1
# chaque session :
python -m fasopulse_annotation serve --annotator A1
python -m fasopulse_annotation stats --annotator A1     # statistiques dans le terminal
```

- **Étendre l'entraînement** avec des articles denses, comme ceux du test (le test ne change jamais) :
  `python -m fasopulse_annotation extend --dry-run` pour voir, puis sans `--dry-run` pour écrire.
  Réglages : `--min-comments 30 --max-comments 150 --comments 400 --seed 2027` ; les articles ajoutés
  viennent après ceux du plan initial, et l'extension est journalisée dans `plan.json` (`extensions`).
- `plan` refuse un corpus non anonymisé, et refuse d'écraser un plan existant (`--force` le refait, **ce qui change le test**).
- Ordre des dossiers : le plus récent d'abord (un article présent dans deux corpus est pris dans le premier).
- Réglages : `--n-test 10 --test-min-comments 30 --test-comments 500 --train-comments 1000 --train-min-comments 5 --train-max-comments 80 --seed 2026`.
  Les bornes d'entraînement évitent de lire un article pour 1 ou 2 commentaires (médiane du corpus : 3).

## 3. Comment c'est construit (ordre de lecture)

| Fichier | Rôle | À regarder |
|---|---|---|
| `src/fasopulse_annotation/corpus.py` | charge et fusionne les corpus anonymisés | le garde-fou « auteur non pseudonymisé » |
| `store.py` | enregistre en **ajout seul** ; la dernière ligne gagne | pourquoi une coupure ne fait rien perdre |
| `plan.py` | choisit test puis entraînement | test : denses, récents, ≤ 2 par rubrique ; entraînement : rubriques à tour de rôle, graine fixe |
| `stats.py` | progression, labels, rythme | les pauses > 5 min ne comptent pas dans le rythme |
| `server.py` | serveur local `127.0.0.1` + API JSON | tableau des routes en tête de fichier ; contrôle de l'en-tête `Host` et du `Content-Length` |
| `static/app.js` | l'interface et les raccourcis | `validate()`, et la règle « textContent, jamais innerHTML » |
| `cli.py` | commandes `plan`, `serve`, `stats` | |

## 4. Les choix et leurs raisons

- **Articles entiers** plutôt que commentaires isolés : la sortie produit est une distribution **par article**.
- **Test d'abord, à l'aveugle** : c'est la référence de l'évaluation ; aucune suggestion de modèle ne doit l'influencer.
- **Cible par article** : sans elle, « favorable » est ambigu sur les articles factuels et l'annotation dérive d'un article à l'autre.
- **Ajout seul** : chaque validation est une ligne ; corriger = ajouter ; l'historique sert aussi aux statistiques de rythme.
- **Local et sans dépendance** : bibliothèque standard Python, une page HTML/JS ; les textes sont affichés en `textContent`
  (un commentaire contenant du HTML ou du script ne peut rien exécuter — vérifié par test navigateur).
- **Requêtes mal adressées refusées** : le serveur n'accepte que l'en-tête `Host` exact `127.0.0.1:<port>` ou
  `localhost:<port>` (sinon **403** : un nom de domaine qui résout vers la machine locale ne peut pas l'atteindre,
  anti-« DNS rebinding ») et un `Content-Length` fait de chiffres (sinon **400**, corps non lu).

## 5. Fichiers produits

| Fichier | Contenu |
|---|---|
| `data/annotation/plan.json` | config, `sources` (chemins des dossiers **tels que tapés** à `plan`, en pratique relatifs à la racine du dépôt, ex. `data/anonymized/lefaso_20261028` ; peut être absolu), liste ordonnée `{post_id, split, corpus, n_comments, section}` (`corpus` = **nom** du dossier) |
| `data/annotation/annotations.jsonl` | `Annotation` du schéma commun (+ `annotated_at`) |
| `data/annotation/articles.jsonl` | `{post_id, annotator, target, unusable, noted_at}` |

Tout est sous `data/` (ignoré par git).

## 6. Tests

```powershell
python -m unittest discover -s services/annotation/tests -t services/annotation
```
Données inventées. Le test navigateur (Playwright, parcours clavier complet, reprise, injection de script) a été fait
lors du développement ; il n'est pas dans la suite automatique (dépendance lourde).

## 7. Prochaines évolutions prévues

- Pré-annotation **pour l'entraînement seulement** (suggestion d'un premier modèle, validée d'une touche).
- Second annotateur sur une partie du test + calcul du kappa (`services/evaluation`).
