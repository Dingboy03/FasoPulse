Expose l'analyse d'un post et de ses commentaires via une API HTTP.
Entrée : titre (+ texte) de l'article et commentaires (JSON).
Sortie : pourcentages agrégés par label, sans aucune vue par auteur ni par commentaire.

---

# Cahier des charges (à implémenter) — `services/inference-api`

> Lire d'abord `docs/DECISIONS.md` (§ « sorties agrégées uniquement »), `libs/common/README.md`.
> Statut : **à faire**. Tâche : T3. Prérequis : aucun (un `FakePredictor` permet de tout tester sans modèle).

## 1. Dépendances

`fastapi`, `uvicorn`, `pydantic>=2` ; extra `[model]` : `torch`, `transformers`.
Les tests utilisent `fastapi.testclient` et **`FakePredictor`** (aucun modèle, aucun réseau).

## 2. Arborescence

```
services/inference-api/
├── pyproject.toml   # fasopulse-inference ; extra [model] ; script fasopulse-api
├── src/fasopulse_inference/
│   ├── __init__.py, __main__.py
│   ├── predictor.py   # Predictor (protocole), HFPredictor, FakePredictor, load_predictor()
│   ├── service.py     # analyze() : logique métier pure, sans HTTP
│   ├── api.py         # FastAPI : routes, validation, clé d'API
│   └── cli.py         # python -m fasopulse_inference serve --model models/<run_id> --port 8000
└── tests/
```

## 3. `predictor.py` — contrat partagé (utilisé aussi par `services/evaluation`)

```python
@dataclass(frozen=True)
class Prediction:
    position: str                 # "favorable" | "defavorable" | "neutre" | "hors_sujet"
    probs: dict[str, float]       # somme = 1
    ironie: float | None = None   # probabilité si le modèle la prédit, sinon None
    toxique: float | None = None

class Predictor(Protocol):
    run_id: str
    version: str                  # "v1" | "v2"
    def predict(self, inputs: list[fasopulse_common.ModelInput]) -> list[Prediction]: ...

class HFPredictor:      # charge models/<run_id>/ (save_pretrained + run.json), batch 32, CPU par défaut
class FakePredictor:    # déterministe, sans dépendance : mots-clés -> position (pour les tests)
def load_predictor(model_dir: Path | None) -> Predictor   # None ou "fake" -> FakePredictor
```
`HFPredictor` construit le texte avec `ModelInput.context(run.json["context_separator"])` et `target`,
en paire de séquences, `truncation="longest_first"` : si la paire dépasse `max_length`, la partie
**la plus longue** perd des jetons en premier (le contexte en général, mais un très long commentaire
peut être tronqué ; correctif du 2026-11-09 : `only_first` échouait sur un commentaire plus long que
`max_length`). Les poids sont chargés avec `use_safetensors=True` : le dossier doit contenir
`model.safetensors`, contrôlé **avant** tout chargement (erreur claire en français, code 2 côté CLI
sinon).

## 4. `service.py` — logique métier

```python
def analyze(predictor: Predictor, title: str, comments: list[dict], text: str | None = None) -> dict
```
- Construit `Post` (hierarchy `nested` si au moins un `parent_id`, sinon `flat`) et `Comment` (ids générés `c1, c2…` si absents),
  vérifie le fil (`validate_thread` après `compute_depths`), construit les entrées `build_inputs(post, comments, predictor.version)`
  (en v2 sur un post `flat` : retomber en v1 et ajouter un avertissement).
- Agrège avec `fasopulse_common.distribution` (comptage : `counts`) **et**
  `fasopulse_common.soft_distribution` (moyenne des probabilités : `percentages`) :
  **seuls des agrégats sortent**.

Réponse (contrat) :
```json
{"total": 120,
 "counts": {"favorable": 40, "defavorable": 55, "neutre": 15, "hors_sujet": 10},
 "percentages": {"favorable": 30.0, "defavorable": 37.5, "neutre": 17.5, "hors_sujet": 15.0},
 "percentages_on_topic": {"favorable": 35.3, "defavorable": 44.1, "neutre": 20.6},
 "ironie_rate": 0.08, "toxique_rate": 0.05,
 "confidence": {"mean_max_prob": 0.81, "low_confidence_share": 0.12},
 "model": {"run_id": "...", "version": "v1"},
 "warnings": ["échantillon faible (< 10 commentaires)"]}
```
**`counts` (CC) et `percentages` (PCC).** `counts` compte, pour chaque label, les commentaires dont
c'est la position **la plus probable** ; `percentages` est la **moyenne des probabilités** par label
(PCC, *probabilistic classify and count*), arrondie au plus fort reste pour une somme de 100.
Méthode **officielle** d'agrégation depuis le 2026-11-13 (`docs/DECISIONS.md`) : le comptage efface
les positions rares (le neutre), la moyenne les conserve — `percentages` ≠ `counts / total` en
général. `percentages_on_topic` = mêmes masses PCC, renormalisées sans `hors_sujet`. L'exemple
ci-dessus illustre un modèle peu tranché (0,7 pour la position, 0,1 pour les trois autres).
`ironie_rate`/`toxique_rate` = `null` si le modèle ne les prédit pas. `low_confidence_share` = part des prédictions
dont la probabilité max < 0,5. Avertissements : < 10 commentaires ; v2 indisponible ; commentaires vides ignorés ;
aucune position la plus probable sur le sujet (`percentages_on_topic` = `null`, voir ci-dessous).

**Avertissement « hors sujet ».** `percentages_on_topic` vaut `null` avec l'avertissement « aucun commentaire n'a
une position la plus probable sur le sujet : percentages_on_topic indisponible » dès qu'aucune position la plus
probable (`counts`, donc le comptage) n'est sur le sujet. Cet avertissement parle du **comptage**, pas des
`percentages` PCC : depuis les masses PCC, il peut rester des probabilités sur le sujet alors qu'aucun commentaire
n'y a sa position la plus probable, et le texte reste vrai. Le dénominateur du mode « sur le sujet » est en effet
un nombre de commentaires ; s'il est nul, aucun pourcentage n'est inventé.

## 5. `api.py`

| Route | Rôle |
|---|---|
| `GET /v1/health` | `{"status": "ok"}` (sans clé) |
| `GET /v1/model` | `{"run_id", "version", "labels"}` |
| `POST /v1/analyze` | corps `{"title": str, "text"?: str, "comments": [{"text": str, "id"?: str, "parent_id"?: str}]}` → réponse § 4 |

- Clé d'API : en-tête `X-API-Key` comparé (`hmac.compare_digest`) à la variable d'environnement `API_KEY` ;
  refuser de démarrer si `API_KEY` vaut la valeur d'exemple de `.env.example`.
- Limites : ≤ 2 000 commentaires, ≤ 5 000 caractères par commentaire (au-delà : 413/422), titre ≤ 500.
- **Aucune** route ne renvoie de prédiction par commentaire ; ne pas journaliser les textes reçus.
- Écoute `127.0.0.1` par défaut.

## 6. Critères d'acceptation

- [ ] Tests avec `TestClient` + `FakePredictor` : contrat de réponse exact, clé absente/fausse → 401, limites → 413/422,
      réponse sans aucun champ par commentaire, v2 → v1 avec avertissement sur un post sans fils.
- [ ] `load_predictor("models/<run_id>")` lit `run.json` (contrat de `services/training`).
- [ ] Aucun texte de commentaire dans les journaux (test qui capture les logs).
- [ ] `python scripts/check_repo.py` OK.

## 7. Utilisation

### 7.1 Installer et tester (sans modèle, sans GPU)

```bash
pip install -e libs/common
pip install -e services/inference-api          # fastapi, uvicorn, pydantic (§1)
python -m unittest discover -s services/inference-api/tests -t services/inference-api
```

Aucun test n'importe `torch` ni `transformers` : la suite passe partout avec
`FakePredictor`, sans l'extra `[model]`. Ce dernier ne sert qu'à
`HFPredictor` : `pip install -e "services/inference-api[model]"`.
`read_run_json` (contrat `run.json` de `services/training`) est testé en
pur Python, indépendamment des bibliothèques de modèle.

### 7.2 Démarrer l'API

La clé d'API est **obligatoire** : l'API refuse de démarrer si `API_KEY` est
absente, vide, ou égale à la valeur factice de `.env.example` (voir `api.py`).

```powershell
# Windows (PowerShell) — FakePredictor, aucun modèle
$env:API_KEY = "<clé-forte-à-saisir>"
python -m fasopulse_inference serve --model fake --port 8000
```

```bash
# Linux/macOS — modèle entraîné par services/training
export API_KEY="<clé-forte-à-saisir>"
python -m fasopulse_inference serve --model models/<run_id> --port 8000
```

`--model` : dossier `models/<run_id>/` → `HFPredictor` (extra `[model]` requis) ;
`fake` ou omis → `FakePredictor` (aucun import de torch). Un dossier de modèle
doit contenir `run.json` et `model.safetensors` (poids au format sûr ; sans ce
fichier, la CLI s'arrête avec le code 2 et un message explicite). `--host`
(127.0.0.1 par défaut) et `--port` (8000) règlent l'écoute. Script équivalent :
`fasopulse-api serve …`.

### 7.3 Routes et codes

| Route | Clé | Réponse / codes |
|---|---|---|
| `GET /v1/health` | sans clé | 200 `{"status": "ok"}` |
| `GET /v1/model` | `X-API-Key` | 200 `{"run_id", "version", "labels"}` ; 401 clé absente/fausse |
| `POST /v1/analyze` | `X-API-Key` | 200 contrat §4 ; 401 ; 413 (> 2 000 commentaires, commentaire > 5 000 caractères) ; 422 (titre > 500 caractères, corps invalide, aucun commentaire exploitable, fil incohérent, prédicteur incohérent) |

Exemple de requête (titres et textes **inventés**) :

```bash
curl -s -H "X-API-Key: $API_KEY" http://127.0.0.1:8000/v1/analyze \
     -H "Content-Type: application/json" \
     -d '{"title": "Titre d essai",
          "text": "Texte d essai",
          "comments": [{"text": "Premier commentaire d essai"},
                       {"text": "Deuxieme commentaire d essai", "parent_id": null}]}'
```

La réponse ne contient **que** des agrégats (contrat §4) : aucun score ni
texte par commentaire ne sort, et rien n'est journalisé côté API.

### 7.4 Comportements définis (figés par des tests)

- **aucun commentaire exploitable** (aucun reçu, ou tous vides) : HTTP 422,
  aucun chiffre inventé ;
- **aucun commentaire dont la position la plus probable est sur le sujet** :
  les masses PCC à 4 labels sont publiées telles quelles et
  `percentages_on_topic` vaut `null` + avertissement (règle décidée sur
  `counts`, pas sur les masses PCC) ;
- **prédicteur incohérent** (il annonce une position « sur le sujet » mais
  aucune masse de probabilité sur le sujet) : HTTP 422, détail générique
  « prédicteur incohérent » (message sans aucun texte reçu), aucun pourcentage
  inventé ;
- **modèle v2 sur un post plat** : entrées construites en v1 + avertissement ;
  `model.version` rapporte le modèle chargé (v2), l'avertissement décrit les
  entrées réellement utilisées ;
- **commentaires vides** (espaces seulement) : ignorés, comptés dans un
  avertissement « N commentaires vides ignorés » ;
- **ids générés** `c1, c2…` en sautant ceux déjà fournis (pas de collision) ;
- **ironie_rate/toxique_rate** : moyenne des probabilités parmi les
  commentaires où le modèle prédit l'attribut ; `null` sinon ;
- `compute_depths` n'est appliqué qu'aux postes `nested` (en `flat`,
  `parent_id`/`depth` restent `None` partout, contrat `libs/common`).
