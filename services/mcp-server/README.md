Expose les mêmes analyses via le Model Context Protocol pour les assistants.
Entrée : appels d'outils MCP (un titre + un lot de commentaires).
Sortie : résultats agrégés JSON (ceux de l'API d'inférence), sans donnée personnelle.

---

# Cahier des charges (à implémenter) — `services/mcp-server`

> Lire d'abord `services/inference-api/README.md` (§ 4 contrat de réponse, § 5 routes).
> Statut : **à faire**. Tâche : T5. Prérequis : T3.

## 1. Principe : adaptateur **mince**

Aucune logique de modèle ici. Chaque outil MCP = **un appel HTTP** à l'API d'inférence, réponse renvoyée telle quelle
(éventuellement résumée en une phrase). Changer de modèle ne doit jamais toucher ce service.

## 2. Dépendances

`mcp` (SDK Python officiel, `FastMCP`), `httpx`. Transport **stdio**.

## 3. Arborescence

```
services/mcp-server/src/fasopulse_mcp/
├── client.py   # InferenceClient(base_url, api_key, timeout=60) : health(), model(), analyze(title, comments, text=None)
├── server.py   # FastMCP("fasopulse") et ses outils
└── cli.py      # python -m fasopulse_mcp  (lit FASOPULSE_API_URL et API_KEY dans l'environnement)
```

## 4. Outils exposés

| Outil | Paramètres | Retour |
|---|---|---|
| `analyze_comments` | `title: str`, `comments: list[str]`, `article_text: str | None` | réponse de `POST /v1/analyze` + `summary` (une phrase : « 46 % défavorables sur 120 commentaires… ») |
| `model_info` | — | `GET /v1/model` |
| `health` | — | `GET /v1/health` |

Descriptions d'outils en français, précisant : « résultat agrégé uniquement, aucune analyse par commentaire ni par auteur ».
**Pas** d'outil qui collecte une page web (la collecte relève de `services/collector` et de sa politique).

## 5. Critères d'acceptation

- [ ] Tests avec un serveur HTTP simulé (`httpx.MockTransport`) : appels corrects, en-tête `X-API-Key`, erreurs HTTP
      traduites en message d'erreur MCP lisible, délai dépassé géré.
- [ ] Aucune clé ni URL en dur ; aucune journalisation des commentaires.
- [ ] Exemple de configuration client MCP (JSON) dans la section « Utilisation » de ce README.
- [ ] `python scripts/check_repo.py` OK.

---

# Visite guidée

Cet adaptateur est fait pour être relu en dix minutes. Il n'y a presque **rien à décider ici** :
c'est la force d'un adaptateur mince.

## V1. Ce qui circule

```
assistant (Claude, IDE…)        serveur MCP (ce service)              API d'inférence
────────────────────────        ────────────────────────              ───────────────
  appel d'outil MCP  ─────────▶ outil ── HTTP + X-API-Key ─────────▶  /v1/health, /v1/model, /v1/analyze
                    ◀──────────── réponse renvoyée telle quelle ◀──── réponse agrégée (contrat § 4)
                                  (+ summary, une phrase, sur analyze_comments)
```

- `client.py` : la seule partie qui connaît le HTTP ; traduit les statuts (401, 413, 422, 5xx)
  et les dépassements de délai en exceptions claires. Les messages ne reprennent **jamais**
  le corps d'une réponse (un 4xx peut contenir des échos) ni un texte de commentaire, et la
  clé ne circule que dans l'en-tête `X-API-Key`.
- `server.py` : `FastMCP("fasopulse")` et trois outils. Un seul enrichissement :
  `summary`, une phrase d'agrégats (voir V2). Le SDK `mcp` n'est importé **que** là :
  client, résumé et ligne de commande fonctionnent sans lui.
- `cli.py` : valide l'environnement **avant** d'importer le SDK, puis lance le transport **stdio**
  (stdout = protocole MCP ; tout message du CLI part sur stderr).

## V2. La formule de `summary` (figée par un test, `tests/test_server.py`)

Une seule phrase, toujours construite de la même façon, à partir de la seule réponse :

```
Sur {total} commentaires : {X} % défavorables, {Y} % favorables, {Z} % neutres, {W} % hors-sujet; {A} % d'ironie, {B} % de toxicité.
```

- `total` s'il est présent, sinon la somme de `counts` ; ni l'un ni l'autre → « Nombre de
  commentaires inconnu » ; et si la réponse n'apporte aucun pourcentage, la phrase dit
  « sans agrégat exploitable » sans fabriquer de chiffre ;
- pourcentages arrondis à l'entier le plus proche, dans l'ordre défavorables, favorables,
  neutres, hors-sujet ;
- taux d'ironie et de toxicité multipliés par 100 et cités seulement si le modèle les prédit
  (sinon `null` au contrat) ; la confiance (`mean_max_prob`…) reste obtenable par l'outil,
  sans être répétée dans la phrase.

La fonction `resume()` ne reçoit **que** la réponse (des agrégats) : elle ne peut pas
dévoiler un commentaire, et le test le prouve en glissant des textes d'essai dans la réponse.

## V3. Confidentialité et sécurité

- **restitution telle quelle** : la réponse de l'API ne contient que des agrégats (contrat § 4),
  le service n'ajoute que `summary` et ne transforme rien ;
- **pas d'outil de collecte** : aucun outil ne télécharge une page, ni lefaso ni ailleurs ;
- **aucun journal** : le paquet n'importe même pas `logging` (testé source à source) ;
- clé d'API : obligatoire, jamais affichée ; la valeur factice « changez-moi » de
  `.env.example` refuse le démarrage (même règle que l'API d'inférence) et l'adresse de l'API
  n'est jamais codée en dur (l'environnement décide) ;
- les refus (clé absente/vide/factice, délai invalide) arrivent **avant** l'import du SDK :
  une configuration déficiente ne peut pas démarrer de serveur.

## V4. Lire le code dans cet ordre

| Fichier | À regarder |
|---|---|
| `src/fasopulse_mcp/client.py` | les trois méthodes, puis `_executer()` : traduction des statuts, clarté des erreurs |
| `src/fasopulse_mcp/server.py` | `resume()` (formule V2), `reponse_avec_resume()`, `create_server()` et les descriptions d'outils |
| `src/fasopulse_mcp/cli.py` | `lire_environnement()` (refus documentés), `main()` (validation avant le SDK) |
| `tests/test_client.py` | chaque rubrique est un critère : appels, erreurs, délai, journaux |
| `tests/test_server.py` | la formule de `summary` lue comme une spécification |

---

# Utilisation

## U1. Installer et tester

```bash
# depuis la racine du dépôt
pip install -e services/mcp-server        # httpx + SDK mcp (épinglé < 2 : API du SDK encore mouvante)
python -m unittest discover -s services/mcp-server/tests -t services/mcp-server
```

La suite est volontairement sans réseau : le HTTP est simulé
(`httpx.MockTransport`), aucun service n'est démarré. Les tests de
câblage du serveur `FastMCP` ne tournent que si le SDK `mcp` est
installé (il l'est grâce à l'installation du service) et sautent avec un
motif explicite sinon.

## U2. Variables d'environnement

| Variable | Obligatoire | Rôle |
|---|---|---|
| `FASOPULSE_API_URL` | oui | adresse de l'API d'inférence (par exemple `http://127.0.0.1:8000`) ; absente ou vide → refus de démarrer |
| `API_KEY` | oui | même clé que celle attendue par l'API d'inférence : absente, vide, ou égale à « changez-moi » (valeur de `.env.example`) → refus de démarrer |
| `FASOPULSE_API_TIMEOUT` | non | délai d'attente en secondes (flottant accepté) ; défaut 60 ; valeur hors norme (`0`, négative, non numérique) → refus de démarrer |

Le démarrage refusé se voit à un code retour 2 et un message sur
stderr ; le message n'affiche jamais la clé lue.

## U3. Démarrer le serveur (transport stdio)

```powershell
# Windows — API d'inférence locale (voir services/inference-api/README.md § 7)
$env:FASOPULSE_API_URL = "http://127.0.0.1:8000"
$env:API_KEY           = "<même-clé-que-l-API-d-inférence>"
python -m fasopulse_mcp
```

Le script `fasopulse-mcp` (installé avec le service) est équivalent.
Sur stdout, **rien d'autre que le protocole MCP** : les messages du CLI
vont sur stderr. La commande fonctionne tant que l'API d'inférence est
allumée : `health` reste l'outil à appeler en premier pour le vérifier.

## U4. Configurer un client MCP (Claude Desktop, IDE…)

JSON à installer côté client ; `command` + `args` + `env` reproduisent
exactement la commande de U3 :

```json
{
  "mcpServers": {
    "fasopulse": {
      "command": "python",
      "args": ["-m", "fasopulse_mcp"],
      "env": {
        "FASOPULSE_API_URL": "http://127.0.0.1:8000",
        "API_KEY": "<clé-forte-à-saisir-ici>",
        "FASOPULSE_API_TIMEOUT": "60"
      }
    }
  }
}
```

Selon le client, ce bloc vit dans `claude_desktop_config.json` (Claude
Desktop), dans `.mcp.json` à la racine d'un projet d'IDE, etc. L'URL
pointe vers l'API d'inférence locale : aligner le port sur celui du
serveur d'inférence (127.0.0.1:8000 par défaut à l'API). La clé n'est
lue que par ce service et l'API d'inférence elle-même.

## U5. Ce que voit le client

Trois outils (`analyze_comments`, `model_info`, `health`). Un appel
`analyze_comments` renvoie la réponse de `POST /v1/analyze` **telle
quelle** — `total`, `counts`, `percentages`, `percentages_on_topic`,
`ironie_rate`, `toxique_rate`, `confidence`, `model`, `warnings`
(contrat § 4), plus la clé `summary`, une phrase d'agrégats (formule
V2). Aucun champ par commentaire ni par auteur ne peut sortir : l'API
amont n'en produit pas et ce service n'en invente pas.

## U6. Messages d'erreur que l'agent recevra

| Situation | Message vu par l'agent |
|---|---|
| clé absente ou fausse côté API | « l'API a répondu 401 (clé d'API absente ou invalide…) » |
| trop de commentaires | « l'API a répondu 413 (charge trop grande…) » |
| titre trop long, fil incohérent | « l'API a répondu 422 (requête rejetée…) » |
| API en panne | « l'API a répondu 500/503 (erreur interne de l'API, à retenter plus tard…) » |
| délai dépassé | « délai dépassé (60 s) sur /v1/analyze… » |
| API injoignable | « API injoignable sur /v1/analyze : vérifiez l'adresse (FASOPULSE_API_URL)… » |

Aucun message ne reprend ni commentaire, ni titre, ni clé : le corps des
réponses d'erreur HTTP n'est même pas lu.

## U7. Tests (faits pour être relus)

| Test | Ce qu'il prouve |
|---|---|
| `test_client.py` | appels corrects (méthode, URL, corps, en-tête), `health` sans clé, réponse telle quelle, statuts traduits sans fuite, délai dépassé, API injoignable, rien dans les journaux |
| `test_server.py` | formule de `summary` (une phrase, zéro chiffre inventé, zéro texte de commentaire), câblage `FastMCP` (trois outils, descriptions françaises, appel réel via le SDK) |
| `test_cli.py` | les trois variables validées, clé factice refusée, sous-processus qui refuse de démarrer (code 2), stdout jamais pollué |
| `test_hygiene.py` | aucun `http://` en dur dans le code, « changez-moi » seulement dans `cli.py`, aucune clé hexadécimale, aucun `logging` |
