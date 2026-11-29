Évalue le modèle sur le test gelé (découpé par article) et mesure l'erreur de distribution.
Entrée : un modèle de `models/` (ou une base de référence), le plan et les annotations.
Sortie : `data/evaluation/<run_id>/metrics.json` + `report.md` (chiffres uniquement).

---

# Cahier des charges (à implémenter) — `services/evaluation`

> Lire d'abord `docs/DECISIONS.md` (§ 5 Évaluation), `services/inference-api/README.md` (§ 3 contrat `Predictor`).
> Statut : **à faire**. Tâche : T4. Prérequis : T3 (`fasopulse_inference.predictor`), T1 (`fasopulse_training.data.load_examples`).

## 1. Dépendances

Bibliothèque standard + `fasopulse-common` + `fasopulse-inference` + `fasopulse-training` (partie T1).
**Pas de scikit-learn** : les métriques sont codées et testées ici (formules courtes, vérifiables à la main).

## 2. Arborescence

```
services/evaluation/src/fasopulse_evaluation/
├── metrics.py     # pur Python
├── agreement.py   # kappa
├── baselines.py   # prédicteurs de référence
├── run.py         # évaluation complète d'un Predictor sur le split test
└── cli.py
```

## 3. `metrics.py`

```python
def confusion(gold: list[str], pred: list[str], labels=LABELS) -> list[list[int]]   # lignes = vérité
def per_class(gold, pred, labels=LABELS) -> dict[str, dict]    # precision, recall, f1, support
def macro_f1(gold, pred, labels=LABELS) -> float                # moyenne des F1 des classes présentes dans gold
def accuracy(gold, pred) -> float
def binary_f1(gold: list[bool], pred: list[bool]) -> float      # ironie, toxique
def article_errors(by_article: dict[str, tuple[list[str], list[str]]], among=POSITIONS) -> dict
    """Pour chaque article : fasopulse_common.distribution_error(pred, gold) ; renvoie
    {"per_article": {post_id: {"mae", "max_abs", "n"}}, "mean_mae", "mean_max_abs"} ;
    calculé deux fois : toutes positions, et `among` sans hors_sujet."""
def bootstrap_ci(by_article, metric_fn, n=1000, seed=2026, alpha=0.05) -> tuple[float, float]
    """Rééchantillonnage des ARTICLES (pas des commentaires)."""
```

## 4. `agreement.py`

```python
def cohen_kappa(a: list[str], b: list[str], labels=LABELS) -> float
def pairwise_agreement(annotation_dir: Path) -> dict
    """Commentaires annotés par ≥ 2 annotateurs : kappa par paire, accord brut, matrice de confusion entre annotateurs.
    Auto-accord : un annotateur « A1 » et sa réannotation « A1-bis » sont traités comme une paire."""
```

## 5. `baselines.py`

- `MajorityPredictor` (classe majoritaire du **train**), `RandomPredictor` (proportions du train, graine fixe),
- `PriorPredictor` (**T12**) : probabilités = proportions des labels du train, **identiques pour chaque commentaire**
  (position = la plus probable, égalité → première du canon `LABELS`) ; c'est la référence « barre à battre » de la
  décision du 2026-11-13,
- `ZeroShotSentimentPredictor` (facultatif, extra `[model]`) : modèle de sentiment `cardiffnlp/twitter-xlm-roberta-base-sentiment`
  (ou chemin local) avec la correspondance positif→favorable, négatif→defavorable, neutre→neutre — c'est l'ancienne
  approche du projet, à battre.

Tous respectent le protocole `Predictor` de `fasopulse_inference.predictor`.

**En PCC, `random` et `prior` donnent exactement le même chiffre** : `RandomPredictor` ne tire au hasard que la
**position** argmax de chaque commentaire, jamais les probabilités — il sert, comme `prior`, les **proportions du
train** pour chaque commentaire. **`prior` est donc la référence à citer** ; `random` ne s'en distingue qu'en CC
(comptage).

## 6. `run.py` et CLI

```
python -m fasopulse_evaluation run --model models/<run_id>          # ou --baseline majority|random|prior|zeroshot
python -m fasopulse_evaluation agreement
python -m fasopulse_evaluation compare data/evaluation/*/metrics.json   # tableau comparatif markdown
```
`metrics.json` : `{run_id, version, n_comments, n_articles, accuracy, macro_f1, macro_f1_ci, per_class, confusion,
ironie_f1, toxique_f1, distribution: {all: {...}, on_topic: {...}}, distribution_pcc: {all: {...}, on_topic: {...}},
created_at}`.
`report.md` : mêmes chiffres en tableaux + rappel de la taille du test. **Aucun texte de commentaire, aucun id de commentaire.**

**Deux blocs de distribution** (décision du 2026-11-13, `docs/DECISIONS.md`) :

- `distribution_pcc` : agrégation **PCC** (moyenne des probabilités des commentaires de l'article,
  `fasopulse_common.soft_distribution`) — **méthode officielle** ; sa structure est celle de `distribution` plus
  `all.mean_mae_ci` (intervalle de confiance à 95 % du MAE, bootstrap **par article**, même graine que `macro_f1_ci`) ;
- `distribution` : agrégation **CC** (*classify and count*, position la plus probable de chaque commentaire), conservée
  **pour comparaison** (structure inchangée : `all` / `on_topic`, `mean_mae`, `mean_max_abs`, `per_article`).

Dans les deux blocs, un article sans commentaire dans la portée (`all` : toutes les positions ; `on_topic` : hors
`hors_sujet`) a `mae`/`max_abs` = `null` et est exclu des moyennes. Dans `report.md`, la ligne principale « Erreur sur
les % par article » est PCC ; CC apparaît en dessous, marqué « comptage (comparaison) ».

## 7. Critères d'acceptation

- [ ] Tests de chaque formule sur des cas calculés à la main (dont kappa = 1, kappa ≈ 0, confusion 4×4).
- [ ] L'évaluation n'utilise **que** le split `test` du plan ; test qui le vérifie.
- [ ] Bootstrap par article reproductible (graine).
- [ ] `run --baseline majority` fonctionne sans torch.
- [ ] `python scripts/check_repo.py` OK.

### 7.1 T12 — agrégation PCC et référence `prior` (décision du 2026-11-13)

1. `evaluate()` garde `distribution` (CC, structure inchangée) et ajoute `distribution_pcc` : même structure, prédiction
   d'article = `soft_distribution` de ses `Prediction.probs`, référence = `distribution` des positions annotées ; même
   règle d'exclusion des articles à portée vide ; `distribution_pcc.all.mean_mae_ci` = bootstrap **par article**
   (`bootstrap_ci`, même graine). `CHAMPS_METRICS` gagne `distribution_pcc` (après `distribution`).
2. `report.md` : la ligne principale « Erreur sur les % par article » est **PCC** ; CC en dessous, marqué
   « comptage (comparaison) ».
3. `PriorPredictor` : `fit(train)` → probabilités = **proportions des labels du train**, identiques pour chaque
   commentaire ; `position` = la plus probable (égalité : première du canon `LABELS`) ; `run_id` `prior`, version `v1` ;
   CLI `--baseline prior`.
4. Le contrôle sur données réelles (`run --model …` / `run --baseline prior`) est fait à la main en relecture,
   hors tests automatisés : aucun chiffre n'est produit par les tests.

---

# Utilisation (T4)

## Préparation

```powershell
pip install -e libs/common services/training services/inference-api services/evaluation
```
(`fasopulse-common`, `fasopulse-training`, `fasopulse-inference` s'installent depuis le dépôt,
jamais depuis PyPI ; `ZeroShotSentimentPredictor` exige en plus `pip install -e "services/evaluation[model]"`).

## Commandes

```powershell
# Évaluer un modèle entraîné (torch/transformers requis) sur le split test :
python -m fasopulse_evaluation run --model models/<run_id>

# Évaluer une baseline (sans torch) :
python -m fasopulse_evaluation run --baseline majority
python -m fasopulse_evaluation run --baseline random
python -m fasopulse_evaluation run --baseline prior            # proportions du train (référence T12)
python -m fasopulse_evaluation run --baseline zeroshot          # extra [model]

# Options courantes de run :
python -m fasopulse_evaluation run --baseline majority `
  --annotation-dir data/annotation --version v1 --out data/evaluation/majority `
  --bootstrap 1000 --seed 2026

# Accord inter-annotateurs (kappa, JSON agrégé sur stdout ou --out fichier) :
python -m fasopulse_evaluation agreement
python -m fasopulse_evaluation agreement --annotation-dir data/annotation --out accord.json

# Comparaison de plusieurs runs d'évaluation (tableau markdown) :
python -m fasopulse_evaluation compare data/evaluation/*/metrics.json
python -m fasopulse_evaluation compare data/evaluation/maj/metrics.json data/evaluation/min/metrics.json --out comparaison.md
```

Colonnes du tableau `compare`, dans cet ordre : `run_id`, `version`, `n_comments`, `n_articles`, `accuracy`,
`macro_f1`, `macro_f1_ci`, `pcc_mae_all`, `pcc_mae_all_ci`, `pcc_mae_on_topic`, `cc_mae_all`, `cc_mae_on_topic`,
`ironie_f1`, `toxique_f1` — **PCC d'abord** (méthode officielle), **CC ensuite** (comptage, comparaison) ;
« — » quand le fichier ne porte pas le bloc (métriques antérieures à T12, sans `distribution_pcc`).

## Sorties

| Chemin (défaut) | Contenu |
|---|---|
| `data/evaluation/<run_id>/metrics.json` | clés exactes du contrat §6 : `run_id`, `version`, `n_comments`, `n_articles`, `accuracy`, `macro_f1`, `macro_f1_ci`, `per_class`, `confusion`, `ironie_f1`, `toxique_f1`, `distribution` (`all` / `on_topic`), `distribution_pcc` (`all` / `on_topic`), `created_at` |
| ↳ `distribution_pcc` | **PCC (méthode officielle)** : `all` et `on_topic` avec `mean_mae`, `mean_max_abs`, `per_article` (`mae`, `max_abs`, `n`) ; `all` porte en plus `mean_mae_ci` = `[bas, haut]` (IC 95 %, bootstrap par article, graine `--seed`) |
| ↳ `distribution` | **CC (comptage, comparaison)** : `all` et `on_topic` avec `mean_mae`, `mean_max_abs`, `per_article` — structure inchangée |
| `data/evaluation/<run_id>/report.md` | les mêmes chiffres en tableaux (aucun texte de commentaire, aucun id de commentaire) ; ligne principale « Erreur sur les % par article » = PCC (avec son IC), puis CC marquée « comptage (comparaison) » |

Codes retour : 0 OK ; 2 entrée invalide ; 3 extra `[model]` manquant.

## Tests

```powershell
python -m unittest discover -s services/evaluation/tests -t services/evaluation
```
Données 100 % inventées ; les sorties de test vont dans des dossiers temporaires.
