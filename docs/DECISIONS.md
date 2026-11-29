# Décisions de conception — FasoPulse

Document vivant : chaque décision est datée et justifiée. Toute remise en cause
passe par une nouvelle entrée, jamais par une réécriture silencieuse.

## 1. But du système

Recevoir un post (titre + commentaires) et restituer l'opinion **en
pourcentages** par position. La sortie est une distribution agrégée ; l'API
n'expose pas de score par commentaire à l'utilisateur final.

## 2. Labels

| Label | Définition |
|---|---|
| `Favorable` | soutient la thèse, l'acteur ou la mesure du post |
| `Défavorable` | s'y oppose |
| `Neutre` | ni soutien ni opposition explicite |
| `Hors-sujet` | ne porte pas sur le sujet du post (dérive, spam, méta) |

Attributs orthogonaux, cumulables avec n'importe quel label :
- `ironie` : le sens littéral est contredit par le contexte ;
- `toxique` : insulte, harcèlement, appel à la violence.

`Hors-sujet` est exclusif des trois autres positions.

## 3. Entrées du modèle

- **v1** : `titre` + `commentaire`.
- **v2** : `titre` + `parent` + `commentaire`.

L'écart v1 → v2 est une **ablation** : il mesure l'apport du commentaire parent.
Le corpus actuel n'ayant aucun champ de réponse, v2 n'est pas évaluable en
l'état ; v1 est la référence.

## 4. Périmètre

- **Pas de NPS** : aucune question de recommandation, aucun score 0-10.
- **Pas de Facebook** : source exclue (conditions d'utilisation, profils
  identifiables, données non consenties).
- **Sorties agrégées uniquement** : aucun écran, export ou endpoint ne montre
  un commentaire attribué à un auteur.

## 5. Évaluation

- **Test gelé découpé par article** : aucune fuite entre entraînement et test ;
  le découpage se fait au niveau de l'article, jamais du commentaire.
- **Erreur de distribution** : sur **8 à 10 articles denses annotés
  entièrement**, comparer la distribution prédite à la distribution de
  référence (MAE par label et écart maximal).
- Les métriques par commentaire (accord, F1) sont secondaires : l'objectif
  produit est la distribution par article.

## 6. Conséquences

- Le collecteur doit être étendu aux réponses de commentaires avant de
  prétendre évaluer v2.
- L'annotation couvre des articles entiers, pas des commentaires isolés.
- Toute donnée publiée passe par `services/anonymizer`.

## 7. Révisions

### 2026-10-27 — Facebook réintégré comme source (révise §4, point « Pas de Facebook »)

- **Décision** : Facebook fait partie du projet. Les données d'un run
  existant (début 2026, page Orange Burkina, ~600 commentaires dont un post
  à ~615) seront intégrées dès qu'elles seront localisées.
- **Rôle** (entraînement ou évaluation hors domaine) : **à trancher** une fois
  les données retrouvées et inventoriées.
- **Conditions** : copie dans `data/raw/` avec SHA-256, anonymisation avant
  toute annotation, sorties agrégées uniquement, aucune redistribution des
  données Facebook. Les motifs initiaux de l'exclusion (conditions
  d'utilisation, profils identifiables, données non consenties) restent des
  risques à documenter dans `docs/data_inventory.md`.
- **Aucune nouvelle collecte Facebook** n'est décidée à ce stade.
- **Limites connues de l'export** : `level: 1` et `replies: []` forcés
  (filiation perdue → `hierarchy = flat`), dates relatives (« 2 j ») non
  normalisées (conserver le texte brut dans `created_at_raw`).

### 2026-10-27 — Commentaire parent disponible sur lefaso 2025+ (précise §3 et §6)

- **Constat** (diagnostic de structure, 19 requêtes) : le gabarit lefaso
  2025-2026 imbrique les réponses, `parent_id` et `depth` sont
  reconstructibles ; le gabarit 2012-2018 est plat, la filiation y est
  définitivement perdue.
- **Conséquence** : v2 (titre + parent + commentaire) est entraînable et
  évaluable **uniquement sur des articles 2025+ collectés à nouveau**. D1 et D3
  restent en v1. L'ablation v1 → v2 se mesure sur le même sous-ensemble
  d'articles 2025+.
- **Schéma** : `parent_id = None` ne signifie « racine » que si le post est
  `hierarchy = nested`. En `hierarchy = flat`, `parent_id` et `depth` valent
  `None` partout (filiation inconnue, et non absente). Voir `libs/common`.

### 2026-10-27 — Données Facebook non retrouvées : Facebook en attente, lefaso prioritaire

- **Constat** : le run Orange Burkina (614 commentaires sauvegardés) n'a laissé
  aucun fichier de données ; seuls subsistent les journaux du notebook et deux
  fichiers d'essai (20 et 10 commentaires).
- **Décision** : Facebook est **mis en attente** (ni re-collecte, ni abandon
  définitif). Le volume manquant est compensé par une collecte lefaso.net
  élargie (articles récents à hiérarchie imbriquée en priorité).

### 2026-10-27 — Couverture lefaso : le plus de rubriques possible, beaucoup d'articles par rubrique

- **Décision** : la collecte lefaso est **stratifiée par rubrique** : toutes les
  rubriques et sous-rubriques découvertes (hors pages de service), avec un
  quota élevé d'articles par rubrique (défaut 300, ajustable).
- **Pourquoi** : diversité thématique pour l'entraînement (politique, société,
  sport, économie…) et éviter qu'une rubrique très commentée domine.
- **Conséquence** : la rubrique devient un attribut du post
  (`Post.section_id`, `Post.section_path`) ; les rapports de collecte et le
  futur découpage train/test se font aussi par rubrique.
- **Correctif du diagnostic** : la date de publication de l'article **est**
  présente dans le HTML (« Publié le … » sous le titre). Le RSS ne sert plus
  qu'à découvrir les articles les plus récents.

### 2026-10-28 — Règles d'anonymisation

- **Auteurs** : HMAC-SHA256 salé du nom normalisé → `auteur_<12 hexa>` ; sel local
  (`ANONYMIZATION_SALT`), stable pour tous les corpus, empreinte dans chaque rapport.
- **Textes de commentaires** : `[EMAIL]`, `[URL]`, `[TEL]`, et `[PSEUDO]` pour les
  pseudos des commentateurs du même article (14 % des commentaires D3 en citent un),
  sauf mots courants et noms présents dans l'article (sujet du débat).
- **Articles** : coordonnées retirées, noms conservés (presse publique, personnalités).
- **Conservés** : ids, URL d'article, dates, fils, rubrique (corpus local uniquement).
  Toute publication exigera une étape supplémentaire (ids hachés, URL retirées, relecture).
- **Audit obligatoire** de la sortie ; une sortie en échec n'est pas utilisée.
- Détails et limites : `services/anonymizer/README.md`.

### 2026-10-28 — Protocole d'annotation (révise §5 « Annotation visée » pour l'organisation)

- **Unité** : articles entiers ; plan figé dans `data/annotation/plan.json` (test d'abord, puis entraînement
  stratifié par rubrique). Le test est annoté **à l'aveugle**, sans aucune suggestion de modèle.
- **Cible par article** : une ligne précisant ce que « favorable » signifie pour l'article ; articles sans enjeu
  (nécrologies, communiqués) marqués inexploitables.
- **Annotateur principal** : l'utilisateur. Volume revu par étapes : test (~500) + ~1 000 entraînement, puis courbe
  d'apprentissage pour décider s'il faut aller vers 3 000.
- **Fiabilité** : second annotateur sur 150-200 commentaires du test (kappa) **ou** réannotation par l'utilisateur de
  10 % du test après ≥ 2 semaines — **à trancher** par l'utilisateur.
- Guide : `docs/guide_annotation.md`.

### 2026-10-28 — Organisation du développement

- Les services restants (training, inference-api, evaluation, mcp-server, ui) sont implémentés par des agents
  OpenCode (modèles gratuits) d'après les cahiers des charges des README ; règles dans `AGENTS.md`, suivi dans
  `docs/TASKS.md`. Claude relit chaque tâche avant validation ; l'utilisateur commite.
- Contrats gelés entre services : schéma `libs/common`, `run.json`, protocole `Predictor`, réponse `/v1/analyze`.

### 2026-11-04 — Extension de l'entraînement par des articles denses ; pas de re-découpage du test

- **Constat** : le test (10 longs débats 2026, 481 commentaires annotés) diffère de l'entraînement de base
  (articles de 5 à 80 commentaires) : hors-sujet 29 % contre 8 % à mi-annotation.
- **Décision** : le test gelé n'est **jamais** mélangé ni redécoupé (annoté à l'aveugle ; choisir un découpage
  après coup biaiserait les chiffres ; le test mesure l'erreur de distribution par article dense).
  L'entraînement est **étendu** avec des articles du même genre (≥ 30 commentaires, fils connus, récents),
  jamais ceux du test : commande `fasopulse_annotation extend` (simulation sur le corpus réel : +7 articles,
  400 commentaires, 5 rubriques).
- **En fin de projet** : le modèle livré pourra être réentraîné sur entraînement + test ; les scores publiés
  restent ceux mesurés sur le test gelé avant ce réentraînement.

### 2026-11-06 — Entraînement sur GPU Kaggle avec export minimal (exception à « aucun envoi externe »)

- **Contexte** : le PC n'a pas de GPU NVIDIA ; l'utilisateur choisit Kaggle et accepte explicitement un envoi
  limité au périmètre ci-dessous.
- **Envoyé** (dataset Kaggle **privé**) : split **entraînement** seul — titre et rubrique des articles, textes des
  commentaires anonymisés, fils de réponses, dernière version des labels ; identifiants remplacés par `p0001:c0001`
  (aucune table de correspondance dans le paquet). Articles inexploitables exclus.
- **Jamais envoyé** : le **test gelé** (évaluation en local, sur CPU) ; auteurs (même pseudonymisés), dates, URL,
  texte des articles, cibles, identifiants d'origine, historique des corrections.
- **Garde-fou** : `fasopulse_training export-kaggle` audite le paquet et refuse l'export en cas d'identifiant d'origine,
  auteur, date, e-mail, téléphone ou article du test. Vérification sur le corpus réel : 0/10 titres et 0/520
  commentaires du test présents ; 83 articles, 1 347 commentaires.
- **Après usage** : supprimer le dataset et les sorties du notebook sur Kaggle.
- La règle « aucun appel à un service externe avec des données du projet » reste valable pour les agents (`AGENTS.md`).

### 2026-11-13 — Agrégation par moyenne des probabilités (PCC) ; barre à battre = proportions du train

- **Constat** (modèle v1, test gelé, 9 articles) : compter la position la plus probable (« CC ») efface la classe
  neutre (6 % prédits en moyenne par article contre 20 % annotés). Moyenne des probabilités (« PCC ») : erreur de
  distribution **23,7 → 14,1 points**, sans réentraînement. Référence sans modèle « proportions du train pour
  chaque article » : **12,5 points** (plus exigeante que le tirage aléatoire, 12,9).
- **Décision** : PCC est la méthode **officielle** d'agrégation (évaluation et API), via
  `fasopulse_common.soft_distribution`. CC reste calculé dans l'évaluation, à titre de comparaison.
  La barre à battre publiée devient **12,5 points** (référence `prior`).
- **Réserve méthodologique** : sur la validation d'origine (8 articles, 76 commentaires, 3 hors-sujet), CC faisait
  mieux que PCC ; la validation est trop petite pour trancher. PCC est retenu comme choix de référence sans
  paramètre ; ayant comparé plusieurs méthodes sur le test, le chiffre 14,1 est légèrement optimiste. **Désormais,
  aucune méthode d'agrégation ne sera plus comparée sur le test** : PCC est figé pour les modèles suivants.
- **API** (`/v1/analyze`, clés inchangées) : `percentages` et `percentages_on_topic` = PCC ; `counts` reste le
  nombre de commentaires dont c'est la position la plus probable (donc `percentages` ≠ `counts / total` en général) ;
  règle « tous hors-sujet → `percentages_on_topic = null` + avertissement » inchangée (décidée sur `counts`).

### 2026-11-17 — Champ facultatif `aux_labels` dans `run.json` (accord de l'utilisateur)

- **Contexte** : les annotations portent deux cases (ironie, toxique) que le modèle v1 n'apprend pas ;
  `/v1/analyze` renvoie donc toujours `ironie_rate` / `toxique_rate` = `null`. T7b propose une tête multitâche
  (6 sorties : 4 positions en softmax, ironie et toxique en sigmoïde).
- **Décision** (accord explicite de l'utilisateur le 2026-11-17) : `run.json` accepte un champ **facultatif**
  `aux_labels`, valeur exacte `["ironie", "toxique"]`. Absent = pas de tête auxiliaire, comportement actuel (tous les
  modèles existants restent valides). Seule évolution autorisée du contrat gelé `run.json` ; aucune autre clé.
- **Conséquences** : T7b (entraînement `--multitask`) et T7c (lecture par `HFPredictor`) peuvent démarrer après T7a.
  Les clés de `/v1/analyze` ne changent pas. Attente réaliste : ~50 exemples d'ironie, F1 probablement faible ;
  l'objectif est de mesurer. La position ne doit pas se dégrader (> 1 point d'erreur PCC = signalé).

### 2026-11-29 — Publication du dépôt public (précise les références des entrées précédentes)

- **Contexte** : le dépôt de travail devient privé (`fasopulse-dev`) ; le dépôt public `fasopulse` en est un export
  propre, sans historique (code, tests, résultats agrégés dans `results/`).
- **Non publiés** : `AGENTS.md`, `docs/TASKS.md`, `.opencode/` (organisation interne du travail avec les agents),
  `CLAUDE.md`, les données (`data/`), les modèles et les journaux. Les mentions de `AGENTS.md` et de `docs/TASKS.md`
  dans les entrées précédentes renvoient au dépôt privé. Le guide d'annotation, cité plus haut sous
  `services/annotation/GUIDE.md`, se trouve désormais dans `docs/guide_annotation.md`.
- **Répartition du travail** : décrite dans la section 9 du README (« Use of AI tools »), conforme à l'entrée
  2026-10-28 « Organisation du développement ».
