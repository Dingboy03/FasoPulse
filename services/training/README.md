Entraîne le classifieur de position (Favorable / Défavorable / Neutre / Hors-sujet).
Entrée : annotations (`data/annotation/`), plan, corpus anonymisés.
Sortie : modèle + tokenizer + `run.json` dans `models/<run_id>/`.

---

# Cahier des charges (à implémenter) — `services/training`

> Lire d'abord `docs/DECISIONS.md`, `libs/common/README.md`.
> Statut : **à faire**. Tâches : T1 (préparation des données), T2 (entraînement), T7 (v2 + multitâche, plus tard).

## 1. But

Fine-tuner un encodeur pré-entraîné pour prédire la **position** d'un commentaire par rapport à son article.
Le modèle n'est **jamais** entraîné ni réglé sur le split `test` (gelé, `data/annotation/plan.json`).

## 2. Dépendances

- T1 : **bibliothèque standard + `fasopulse-common` uniquement** (testable sans GPU ni réseau).
- T2 : `torch`, `transformers`, `accelerate`, `numpy`. Installation : `pip install -e "services/training[train]"`
  (extra `train` dans `pyproject.toml` ; T1 ne doit pas importer torch).

## 3. Arborescence attendue

```
services/training/
├── pyproject.toml            # nom fasopulse-training ; extra [train] ; script fasopulse-train
├── README.md                 # ce fichier (garder la spec, ajouter « Utilisation »)
├── src/fasopulse_training/
│   ├── __init__.py, __main__.py
│   ├── data.py               # T1 — pur Python
│   ├── train.py              # T2 — torch / transformers
│   └── cli.py
└── tests/                    # unittest, données inventées
```

## 4. T1 — `data.py` (pur Python)

```python
LABELS: tuple[str, ...] = ("favorable", "defavorable", "neutre", "hors_sujet")   # ordre = indices 0..3

@dataclass(frozen=True)
class Example:
    comment_id: str
    post_id: str
    section: str | None
    context: str            # ModelInput.context(sep) de fasopulse_common
    target: str             # texte du commentaire normalisé
    label: int              # index dans LABELS
    ironie: bool
    toxique: bool

def load_examples(annotation_dir: Path, version: str = "v1", annotator: str | None = None,
                  sep: str = " | ") -> dict[str, list[Example]]:
    """Renvoie {"train": [...], "test": [...]} à partir de plan.json (sources + split par article),
    `sources` résolues dans cet ordre : chemin absolu ; chemin relatif existant depuis le dossier courant
    (cas normal : « data/anonymized/<corpus> » tapé depuis la racine) ; sinon <parent de annotation_dir>/anonymized/<nom>.
    Lignes illisibles de annotations.jsonl / articles.jsonl (coupure en pleine écriture) : ignorées et comptées
    (stats « unreadable_lines »), comme le fait AnnotationStore.
    des corpus anonymisés et de annotations.jsonl (dernière ligne par (comment_id, annotateur) ;
    si plusieurs annotateurs et annotator=None : ne garder que les commentaires où ils sont d'accord).
    Exclut les articles notés « unusable » dans articles.jsonl.
    v2 : utilise fasopulse_common.build_input(..., "v2") ; un post `flat` lève ValueError → l'exclure
    en v2 et le compter dans les statistiques renvoyées par describe()."""

def split_train_val(train: list[Example], val_ratio: float = 0.1, seed: int = 2026) -> tuple[list, list]:
    """Découpage PAR ARTICLE (jamais un article dans les deux) ; reproductible."""

def subsample_articles(examples: list[Example], fraction: float, seed: int = 2026) -> list[Example]:
    """Pour la courbe d'apprentissage : garde `fraction` des ARTICLES (pas des commentaires)."""

def class_weights(examples: list[Example]) -> list[float]:
    """Poids inverses de la fréquence, normalisés pour que leur moyenne vaille 1 ; classe absente → 0."""

def describe(examples: dict[str, list[Example]]) -> dict:
    """Comptes par split, par label, par rubrique ; aucun texte."""
```

Tests T1 (obligatoires) : découpage par article sans fuite ; reproductibilité (même graine → même découpage) ;
dernière annotation gagnante ; accord multi-annotateurs ; article inexploitable exclu ; v2 exclut les posts `flat` ;
`class_weights` sur un cas calculé à la main ; **aucun exemple du split test dans train/val**.

## 5. T2 — `train.py`

```python
@dataclass
class TrainConfig:
    base_model: str = "xlm-roberta-base"   # ou chemin local (ex. modèle twitter-xlm-roberta déjà téléchargé)
    version: str = "v1"                    # v1 | v2
    max_length: int = 256                  # paire (context, target) ; troncature longest_first
    epochs: int = 4
    lr: float = 2e-5
    batch_size: int = 16
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    seed: int = 2026
    fraction: float = 1.0                  # courbe d'apprentissage
    val_ratio: float = 0.1

def train(cfg: TrainConfig, annotation_dir: Path, out_dir: Path) -> Path:
    """AutoModelForSequenceClassification(num_labels=4), perte pondérée (class_weights),
    meilleur epoch choisi sur la macro-F1 de VALIDATION, sauvegarde save_pretrained + tokenizer
    dans out_dir/<run_id>/ avec run.json. Renvoie le dossier."""
```

`run_id` = `AAAAMMJJ-HHMM-<version>-<nom court du modèle>-f<fraction>`.

`run.json` (contrat lu par `inference-api` et `evaluation`) :
```json
{"run_id": "...", "base_model": "...", "version": "v1", "labels": ["favorable","defavorable","neutre","hors_sujet"],
 "context_separator": " | ", "max_length": 256, "config": {...}, "data": {"train": 900, "val": 100, "by_label": {...},
 "plan_sha256": "...", "annotations_sha256": "..."}, "val_metrics": {"macro_f1": 0.0, "accuracy": 0.0},
 "created_at": "ISO 8601"}
```

CLI :
```
python -m fasopulse_training describe --version v1
python -m fasopulse_training train --base-model xlm-roberta-base --version v1 --epochs 4
python -m fasopulse_training curve --fractions 0.25 0.5 0.75 1.0     # 4 entraînements → courbe
```

Modèles à comparer (dans cet ordre) : `xlm-roberta-base`, `camembert-base`, `Davlan/afro-xlmr-base`,
puis le `twitter-xlm-roberta-base` déjà présent localement (chemin passé en `--base-model`).
GPU : si aucun GPU local, l'utilisateur lance sur Colab/Kaggle (prévoir que tous les chemins soient des arguments).

Tests T2 : marqués `@unittest.skipUnless(os.environ.get("FASOPULSE_SLOW") == "1", ...)` ; un entraînement
de 2 pas sur un modèle minuscule ; vérifier que `run.json` respecte le contrat ci-dessus.

## 6. Critères d'acceptation

- [ ] `python -m unittest discover -s services/training/tests -t services/training` passe **sans torch installé** (T1).
- [ ] Aucun accès au split `test` dans `train.py` (test dédié qui le vérifie).
- [ ] `run.json` conforme au contrat ; `labels` dans l'ordre de `LABELS`.
- [ ] Aucun texte de commentaire dans les journaux, ou `run.json`.
- [ ] `python scripts/check_repo.py` OK ; rien sous `models/` ni `data/` dans git.

## 7. Ne pas faire

Modifier `libs/common` (demander) ; télécharger des données ; pousser des poids dans git ; régler un
hyperparamètre sur le test ; évaluer ici (c'est `services/evaluation`).

## 8. Utilisation

### Installer et tester (T1, sans GPU)

```bash
pip install -e libs/common          # une fois (jamais dans dependencies)
pip install -e services/training    # T1 : bibliothèque standard + fasopulse_common
python -m unittest discover -s services/training/tests -t services/training
```

Aucun test de T1 n'importe `torch` ni `transformers` : la suite doit passer sur une machine nue.
L'extra `[train]` (torch, transformers, accelerate, numpy) n'est nécessaire que pour T2 :
`pip install -e "services/training[train]"`.

### Décrire les données (T1)

```bash
# comptes par split, par label, par rubrique — aucun texte, aucun auteur
python -m fasopulse_training describe --version v1
python -m fasopulse_training describe --version v2
python -m fasopulse_training describe --annotator A1            # un seul annotateur
python -m fasopulse_training describe --version v1 --json       # machine / STATUS
```

Options : `--annotation-dir` (défaut `data/annotation`), `--sep` (défaut `" | "`).
Les corpus anonymisés sont retrouvés depuis `sources` de `plan.json`, **telles
que tapées** par l'outil d'annotation, dans cet ordre exact :

1. chemin **absolu** (`/…/data/anonymized/lefaso_20261028`, ou la forme
   Windows équivalente) : utilisé tel quel (si le dossier n'existe pas,
   l'erreur est explicite) ;
2. chemin **relatif existant depuis le dossier courant** — cas normal quand on
   lance la commande depuis la racine du dépôt :
   `data/anonymized/lefaso_20261028` ;
3. repli : `<parent de annotation-dir>/anonymized/<nom>`, utile pour un
   **nom simple** (ex. `lefaso_20261028` → `data/anonymized/lefaso_20261028`).
   `<nom>` est le dernier segment de la source : `data/anonymized/lefaso_20261028`
   mène au **même** dossier, et jamais à
   `data/anonymized/data/anonymized/lefaso_20261028`.

Les lignes illisibles de `annotations.jsonl` et `articles.jsonl` (coupure en
pleine écriture, objet hors schéma) sont ignorées et comptées dans
`stats["unreadable_lines"]` (détail `unreadable_annotations` /
`unreadable_articles`) ; une ligne vide est ignorée sans être comptée.
Codes retour : `0` OK, `2` entrée invalide, `3` environnement
d'entraînement manquant (voir plus bas).

### Entraîner (T2, extra `[train]` requis)

```bash
pip install -e "services/training[train]"   # torch, transformers, accelerate, numpy
python -m fasopulse_training train \
    --base-model xlm-roberta-base --version v1 --epochs 4 \
    --annotation-dir data/annotation --out-dir models
```

Tous les chemins sont des options `--annotation-dir` / `--out-dir` :
le dossier de travail est choisi par l'utilisateur, le service ne
suppose aucun emplacement. `--base-model`
accepte un **chemin local** (modèle déjà téléchargé, ex.
`models/twitter-xlm-roberta-base`) ; s'il est un nom HF absent du cache,
`transformers` peut le télécharger au premier appel (comportement de la
bibliothèque, sans `local_files_only=True`) : pour un run hors ligne,
passer un dossier local déjà présent. Le service, lui, ne collecte ni
n'envoie aucune donnée du projet. Options
et valeurs par défaut = `TrainConfig` du §5 : `--epochs 4`,
`--learning-rate 2e-5`, `--batch-size 16`, `--max-length 256`,
`--weight-decay 0.01`, `--warmup-ratio 0.1`, `--seed 2026`,
`--fraction 1.0`, `--val-ratio 0.1`, `--sep " | "`, plus deux options
additives (voir « Entraîner sur GPU ») : `--device auto|cpu|cuda`
(défaut `auto`) et `--fp16` (désactivé par défaut).

Ce que la commande fait, en résumé (détails dans la docstring du module) :

1. **seul le split `train` du plan est lu** — data["test"] reste gelé,
   jamais touché, même pas pour une statistique ;
2. découpage entraînement/validation **par article**
   (`split_train_val`, T1), puis `--fraction` s'applique à
   l'entraînement seulement : la validation, identique d'un point de
   courbe à l'autre, sert à choisir le **meilleur epoch** (macro-F1,
   codée en pur Python sans scikit-learn) ;
3. perte pondérée par `class_weights` (T1), AdamW, réchauffement
   linéaire sur `warmup_ratio` des pas, truncation `longest_first`
   (correctif 2026-11-09) : si la paire (contexte, commentaire) dépasse
   `--max-length`, c'est la partie **la plus longue** qui perd des
   jetons d'abord — le contexte (titre, ou titre + parent en v2) dans le
   cas courant, et **un commentaire plus long à lui seul que
   `--max-length` est tronqué, pas refusé ni gardé intact** ;
4. sauvegarde dans `out_dir/<run_id>/` (`save_pretrained` du modèle et
   du tokenizer + `run.json`), avec
   `run_id = AAAAMMJJ-HHMM-<version>-<nom court du modèle>-f<fraction>`.

Le périphérique est résolu **avant** toute lecture de données :
`--device auto` choisit `cuda` si `torch.cuda.is_available()`, sinon
`cpu` ; `--device cuda` sur une machine sans CUDA s'arrête avec un
message clair (code 2). Le modèle, les lots et l'évaluation sont
déplacés sur ce périphérique, et le périphérique **effectif** (jamais
`auto`) est écrit dans `run.json` sous `config.device`.

`run.json` suit le contrat §5 (`labels` dans l'ordre de `LABELS`, SHA-256
du **contenu** de `plan.json` et `annotations.jsonl`, `val_metrics` du
meilleur epoch…) ; il est lu tel quel par
`inference-api.read_run_json` et `services/evaluation`. Sans validation
(`--val-ratio 0` ou corpus à un article), le dernier epoch est gardé et
`val_metrics` reste **vide** (métrique non calculable, jamais inventée).
Clé `val_by_label` (effectifs de validation) : complément agrégé ignoré
par les lecteurs du contrat.

### Entraîner sur GPU

Le service ne collecte ni n'envoie **aucune donnée du projet** : les
commandes ci-dessous ne transmettent ni commentaire, ni annotation, ni
identifiant à un service externe. En revanche, `from_pretrained` peut
télécharger un `base_model` absent du cache Hugging Face (comportement
de `transformers`, qui n'est pas appelé avec `local_files_only=True`) :
pour un run strictement hors ligne, passer un dossier local déjà
présent. Le choix de la machine d'exécution (poste de travail, serveur,
notebook) appartient à l'utilisateur.

1. **Installer un torch CUDA** (l'extra `[train]` installe le torch par
   défaut, souvent CPU). Exemple pour CUDA 12.4 — adapter la version à
   la carte et au pilote :

   ```bash
   pip install --index-url https://download.pytorch.org/whl/cu124 torch
   pip install -e "services/training[train]"   # transformers, accelerate, numpy
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```

   La seconde valeur doit être `True` ; sinon le service retombera sur
   `cpu` avec `--device auto`.

2. **Lancer l'entraînement** avec le périphérique explicite (ou `auto`,
   qui choisit `cuda` dès que CUDA est disponible) :

   ```bash
   # auto : cuda si torch.cuda.is_available(), sinon cpu (défaut)
   python -m fasopulse_training train \
       --base-model models/twitter-xlm-roberta-base --version v1 \
       --device auto --annotation-dir data/annotation --out-dir models

   # cuda explicite + précision mixte float16 (mémoire réduite, plus rapide)
   python -m fasopulse_training train \
       --base-model models/twitter-xlm-roberta-base --version v1 \
       --device cuda --fp16 --batch-size 32 \
       --annotation-dir data/annotation --out-dir models
   ```

3. **Comportements garantis** :

   - `--device auto` (défaut) → `cuda` si `torch.cuda.is_available()`,
     sinon `cpu` ; `--device cpu` force le CPU même avec un GPU ;
   - `--device cuda` sur une machine sans CUDA → message explicite et
     **code 2**, avant toute lecture de données ;
   - `--fp16` (désactivé par défaut) active `torch.autocast` en float16
     + `GradScaler`, **uniquement sur CUDA** ; demandé sur CPU, il est
     refusé (code 2) plutôt qu'ignoré en silence ;
   - le périphérique **effectif** est écrit dans `run.json`
     (`config.device`), jamais la valeur `auto` ; le modèle, les lots et
     l'évaluation sont tous déplacés sur ce périphérique.

La courbe d'apprentissage accepte les mêmes options (`--device`,
`--fp16`) : chaque point est un run complet, donc chaque point résout le
périphérique de la même façon.

### Courbe d'apprentissage (T2)

```bash
python -m fasopulse_training curve \
    --fractions 0.25 0.5 0.75 1.0 \
    --annotation-dir data/annotation --out-dir models
```

Un `train` complet par fraction (même graine, même validation) : chaque
fraction n'affecte que la taille d'entraînement ; à graine égale, les
sous-ensembles sont emboîtés (point 0.25 ⊂ point 0.5 ⊂ …). Les fractions
sont dédoublées et triées, hors ]0, 1] → code 2. Sortie :

- un dossier de run par fraction (même format que `train`) ;
- `out_dir/curve.json` — **agrégats seulement**, aucun texte de
  commentaire, jamais un auteur :
  ```json
  {"created_at": "…", "base_model": "…", "version": "v1", "seed": 2026,
   "points": [{"fraction": 0.25, "run_id": "…", "train": n, "val": n,
               "val_metrics": {"macro_f1": x, "accuracy": y}}, …]}
  ```
- un résumé imprimé : une ligne par point (fraction, taille d'entraînement,
  macro-F1), plus le chemin de `curve.json` — uniquement des chiffres
  agrégés, sans aucun texte de commentaire ni identifiant d'article.

### Codes retour des commandes d'entraînement

| Code | Signification |
|---|---|
| `0` | OK |
| `2` | entrée invalide : option hors bornes (`--epochs 0`, `--fraction 0`…), plan/corpus illisible, aucun exemple d'entraînement, fraction trop petite, `--device cuda` sans CUDA, `--fp16` hors CUDA |
| `3` | torch / transformers / numpy absents : « ERREUR : l'entraînement exige torch, transformers et numpy — installez l'extra : pip install -e "services/training[train]" » (échec explicite, sans crash d'import et sans lire les données) |

### Tests lents (T2) : FASOPULSE_SLOW

Les entraînements réels des tests tournent sur un mini-BERT **construit
localement** (aucun téléchargement, aucun réseau) :

```bash
FASOPULSE_SLOW=1 python -m unittest discover -s services/training/tests -t services/training
```

Sans la variable, ils sont sautés : la suite reste rapide et pure. Les
runs lents sont **forcés en `cpu`** (`TrainConfig(device="cpu")`) : ils
restent reproductibles avec ou sans GPU ; la résolution `auto`/`cuda` est
couverte par les tests rapides de `resolve_device`.

```python
from pathlib import Path
from fasopulse_training import class_weights, describe, load_examples, split_train_val

data = load_examples(Path("data/annotation"), version="v1")
train, val = split_train_val(data["train"], val_ratio=0.1, seed=2026)  # par article
weights = class_weights(train)          # moyenne 1, classe absente -> 0
print(describe(data))                   # comptes seulement
```

### Lire `data.py` dans cet ordre

| Partie | À regarder |
|---|---|
| `_read_plan`, `_corpus_dir` | comment le plan et les corpus anonymisés se rejoignent : absolu → relatif au cwd (`data/anonymized/<source>`) → repli `<parent>/anonymized/<nom>` |
| `_read_tolerant`, `_read_annotations`, `_load_unusable_posts` | lecture ligne à ligne tolérante aux coupures : lignes illisibles ignorées **et comptées** (`unreadable_lines`), ligne vide non comptée |
| `_group_annotations`, `_select_annotation` | « dernière ligne gagnante » par (commentaire, annotateur) ; accord multi-annotateurs (ironie/toxique cumulés en OU) |
| `_load_unusable_posts` | dernière note gagne **par annotateur** ; un seul `unusable: true` exclut tout l'article (conservateur), et seuls les articles du plan sont comptés |
| `load_examples` | assemblage v1/v2 via `fasopulse_common.build_input` ; posts `flat` écartés **en bloc** en v2 (même sans commentaire annoté) **et comptés** |
| `split_train_val`, `subsample_articles` | découpages **par article**, graine fixe (2026 par défaut) |
| `class_weights`, `describe` | `w_c = N/(K·n_c)` (moyenne 1 sur les exemples) ; comptes sans texte |

### Lire `train.py` dans cet ordre

| Partie | À regarder |
|---|---|
| `TrainConfig` | les 11 champs exacts du §5, valeurs par défaut comprises, plus deux ajouts additifs : `device` (`auto`) et `fp16` (`False`) |
| `resolve_device` | **fonction pure** `resolve_device(demande, cuda_disponible)` : `auto` → cuda si disponible sinon cpu, `cuda` absent → `ValueError` (code 2), testable sans torch |
| `_load_examples` (alias) | le **point d'accès unique aux données** : les tests l'espionnent pour prouver que `data["test"]` n'est jamais lu |
| `prepare_examples` | `load_examples` → `data["train"]` seul → `split_train_val` (par article) → `subsample_articles` (entraînement seulement) ; validation vide possible, entraînement vide → erreur explicite |
| `build_run_id`, `model_short_name` | `AAAAMMJJ-HHMM-<version>-<nom court>-f<fraction>` ; fraction compacte (`f1`, `f0.25`) ; UTC |
| `build_run_json`, `write_run_json` | contrat §5 complet en pur Python (valide par `inference-api.read_run_json`) |
| `macro_f1`, `accuracy` | métriques pur Python (pas de scikit-learn) ; labels = union de y_true et y_pred, F1=0 quand non calculable |
| `_imports_lourds` | torch/transformers/numpy importés **paresseusement** ; en cas d'absence, message d'installation → code 3 en CLI |
| `tokenizer_contexts`, `_sur_peripherique` | paire (contexte, cible), `truncation="longest_first"` : la partie la plus longue perd des jetons d'abord (le contexte en général) ; **un très long commentaire peut donc être tronqué** ; puis déplacement des tenseurs du lot sur le périphérique |
| `_creer_scaler` | `GradScaler` de la précision mixte, inactif hors `--fp16`/CUDA (passe-plat) |
| `train` | §0 périphérique résolu avant les données (cuda absent/fp16 sur cpu → `ValueError`), §a données, §b graines (random/numpy/torch + cuda), §c lots sur le périphérique (random.seed + epoch, autocast fp16), §d meilleur epoch sur la validation, §e `save_pretrained` + `run.json` (`config.device` effectif) |
| `curve` | un `train` par fraction (dédoublées, triées), `curve.json` d'agrégats |

Les fixtures de `tests/fixtures.py` sont **entièrement inventées** : elles écrivent la
disposition `annotation/` + `anonymized/` dans un dossier temporaire, sans jamais lire
`data/`.


### Entraîner sur un GPU Kaggle (décision du 2026-11-06)

```powershell
python -m fasopulse_training export-kaggle      # → data/export/fasopulse_kaggle.zip (ignoré par git)
```
Le paquet ne contient que l'**entraînement**, réduit au strict nécessaire (titre et rubrique, commentaires
anonymisés, fils, dernière version des labels), avec des identifiants neutres (`p0001:c0001`). Il ne contient
**jamais** le test, ni auteur, date, URL, texte d'article, cible ou identifiant d'origine ; un audit refuse l'export
au moindre doute (motifs e-mail et téléphone **partagés** avec l'anonymiseur, `libs/common/pii.py` : les numéros
`07 12 34 56` et `06 12 34 56 78` sont reconnus). Le mode d'emploi pas à pas est dans `KAGGLE.md`, à l'intérieur du
paquet. L'évaluation se fait ensuite **sur le PC**, sur le test gelé :
`python -m fasopulse_evaluation run --model models/<run_id>`.

Robustesse de l'export (correctif T11 du 2026-11-13) :

- `articles.jsonl` est lu par la fonction de T1 (`data._load_unusable_posts`) : une ligne tronquée en pleine
  écriture (même au milieu d'un caractère accentué) ou une ligne JSON valide qui n'est pas un objet (`null`, `[]`)
  est **ignorée et comptée**, jamais un plantage ;
- une réponse dont le parent n'est pas dans le fil exporté repasse à la racine (`parent_id=None`, `depth=0`) et
  est comptée (`parents_absents`) ;
- un élément de plan sans `post_id` est ignoré et compté (`plan_sans_post_id`), comme dans `load_examples` ;
- 0 annotation d'entraînement → `ExportError("aucune annotation d'entraînement")`, **aucun zip écrit** ;
- l'écriture est **atomique** : le zip est écrit dans `<out>.tmp` puis renommé par `os.replace` ; en cas d'erreur,
  le `.tmp` est supprimé et rien n'est laissé à l'emplacement final (un paquet d'une export précédente n'est
  jamais remplacé par un zip partiel).

La commande affiche les comptes du paquet **et** ce qui a été ignoré — uniquement des nombres :

```
paquet Kaggle → data/export/fasopulse_kaggle.zip
  83 articles, 1347 commentaires, 1347 annotations (entraînement seul ; test resté sur le PC)
  lignes illisibles ignorées : 0 (annotations 0, articles 0)
  réponses de parent absent remises à la racine : 0
  éléments de plan ignorés (sans post_id) : 0
  audit : OK (…)
```

Toute `ExportError` (audit refusé, paquet vide) est affichée en clair (`ERREUR : export impossible — …`) avec le
code retour `2`.

---

# Cahier des charges T7 — v2 (commentaire parent) et multitâche ironie / toxique

> Écrit par Claude le 2026-11-13. Lire d'abord `docs/DECISIONS.md` (entrées 2026-10-27 « parent » et 2026-11-13
> « PCC »). Trois tâches : **T7a** (ce service), puis — l'utilisateur ayant accepté l'ajout de `aux_labels` à
> `run.json` le 2026-11-17 — **T7b** (ce service) et **T7c** (`services/inference-api`).

## T7.0 Données (mesurées le 2026-11-13, sans texte)

| | v1 | v2 |
|---|---|---|
| Entraînement | 1 347 comm. / 83 articles | 1 080 comm. / 63 articles (20 articles `flat` écartés) — ≈ 421 réponses avec parent |
| Test gelé | 481 / 9 | 481 / 9 — ≈ 330 réponses avec parent (**69 %**) |
| Ironie / toxique (train v2 · test) | | 48 / 62 · 43 / 27 |

Le test est fait de longs débats où la plupart des commentaires **répondent** à quelqu'un : c'est la raison de la v2.

## T7a — ablation v2, à armes égales (`data.py`, `train.py`, `cli.py`, `export.py`)

1. **`--only-nested`** (`train`, `curve`, `describe`) : ne garde que les articles à fils connus (`nested`), avec la
   **même règle** que l'exclusion v2 ; permet d'entraîner une v1 sur exactement les 63 articles de la v2.
   Tests : mêmes `post_id` en v1 `--only-nested` et en v2 ; `describe` affiche les articles écartés.
2. **Taux de troncature** : `run.json["data"]["truncated_pairs"]` = nombre de paires (contexte, commentaire) dont la
   longueur en jetons dépasse `max_length` (le contexte v2 est plus long). Champ **ajouté** dans `data` (aucun
   champ existant modifié). Test avec un faux tokenizer.
3. **`KAGGLE.md`** (dans `export.py`) : ajouter le protocole ci-dessous en cellules prêtes à copier (boucle sur les
   graines, `models.zip` final). Vérifier par un test que `describe --version v2` fonctionne sur un paquet exporté.

**Protocole figé (avant tout run)** — camembert-base, hyperparamètres du run v1 (`epochs 4, lr 2e-5, batch 16,
max_length 256`), graines **2026, 2027, 2028** :
- `v1 --only-nested` × 3 graines et `v2` × 3 graines (même découpage val, même test) ;
- métrique principale : **erreur de distribution PCC** sur le test (`distribution_pcc.all.mean_mae`, T12) ;
  secondaires : macro-F1, erreur PCC `on_topic` ; rapporter **moyenne et min–max sur les 3 graines** ;
- **règle de décision** : la v2 est retenue si sa moyenne PCC est inférieure d'**au moins 2 points** à celle de
  `v1 --only-nested`. Comparer aussi à la référence `prior` (12,5) : tant qu'aucun modèle ne passe sous 12,5,
  le dire dans le README ;
- aucun autre réglage n'est choisi sur le test (val uniquement).

## T7b — tête multitâche (`train.py`), après accord utilisateur

1. **Un seul modèle, 6 sorties** : `AutoModelForSequenceClassification(num_labels=6)` — logits `0-3` = position
   (softmax, perte d'entropie croisée pondérée existante), logit `4` = ironie, logit `5` = toxique (sigmoïde,
   `BCEWithLogitsLoss` avec `pos_weight = négatifs / positifs` du train). Perte : `CE + 0,5 × (BCE_ironie + BCE_toxique)`.
   Le modèle reste chargeable par `from_pretrained` sans code spécifique.
2. Option `--multitask` (désactivée par défaut : les runs v1/v2 de T7a restent à 4 sorties).
3. **`run.json`** : champ **optionnel** `aux_labels: ["ironie", "toxique"]` (absent = pas de tête auxiliaire) ;
   `val_metrics` ajoute `ironie_f1`, `toxique_f1` (seuil 0,5, fixé).
4. Tests sans torch : construction de la perte sur des tenseurs factices (si torch absent : test lent) ; `run.json`
   avec et sans `aux_labels`.
5. Protocole : meilleure version de T7a, avec et sans `--multitask`, 3 graines ; vérifier que l'erreur PCC de la
   position **ne se dégrade pas** (> 1 point = signalé). Attente réaliste : avec ~50 exemples positifs, F1 ironie
   faible ; l'objectif est de **mesurer**, pas de promettre.

## T7c — `services/inference-api` (après T7b)

`read_run_json` accepte `aux_labels` (optionnel, valeurs exactes `["ironie", "toxique"]`) ; `HFPredictor` : si
présent, `probs` = softmax des logits `0-3`, `ironie` / `toxique` = sigmoïde des logits `4` / `5` ; sinon
comportement actuel (`None`). Les clés de `/v1/analyze` ne changent pas (`ironie_rate`, `toxique_rate` deviennent
non nulles). Tests avec un faux modèle.

## Ne pas faire (T7)

Ne pas modifier le test gelé ni le plan ; ne pas comparer de méthode d'agrégation sur le test ; ne pas choisir un
seuil ironie/toxique sur le test ; aucun texte de commentaire dans `run.json`, les journaux ou les rapports.
