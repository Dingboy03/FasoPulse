Pseudonymise les auteurs et retire les identifiants personnels des textes.
Entrée : corpus brut au schéma commun (`data/raw/<corpus>/posts.jsonl`, `comments.jsonl`).
Sortie : corpus anonymisé dans `data/anonymized/<corpus>/` (auteurs hachés, sel local) + `report.json`.

---

# Visite guidée

Ce document explique **ce que fait l'anonymiseur, pourquoi, et où le lire dans le code**.
Il est écrit pour qu'on puisse reprendre, modifier ou défendre chaque choix (soutenance, revue de code).

## 1. Le problème

Les commentaires lefaso contiennent des données personnelles à trois endroits :

| Où | Exemple (inventé) | Fréquence mesurée sur D3 (3 318 commentaires) |
|---|---|---|
| champ `author` | « Wendkouni Fictif » | 100 % des commentaires signés |
| pseudo d'un **autre** commentateur cité dans le texte | « Merci Wendkouni, mais… » | **14 %** des commentaires |
| sa **propre** signature dans le texte | « … Cordialement, Wendkouni » | 2 % |
| coordonnées (e-mail, URL, téléphone) | « écrivez-moi à … » | < 0,1 % des commentaires (surtout dans les **articles** : 81 téléphones de communiqués) |

Conclusion : hacher le champ `author` ne suffit pas, **les noms cités dans les textes sont la vraie fuite**.

## 2. Ce que fait l'anonymiseur

| Champ | Traitement | Pourquoi |
|---|---|---|
| `Comment.author` | → `auteur_<12 hexa>` (HMAC du nom normalisé, avec le sel) ; `None` reste `None` | garder « même auteur = même pseudo » (dédoublonnage, éviter qu'un auteur prolifique domine, séparer train/test par auteur) sans savoir qui c'est |
| `Comment.text` | e-mail → `[EMAIL]`, URL → `[URL]`, téléphone → `[TEL]`, pseudo d'un commentateur du même article → `[PSEUDO]` | voir §1 |
| `Post.title`, `Post.text` | `[EMAIL]`, `[URL]`, `[TEL]` seulement ; **les noms sont gardés** | article de presse public : les personnes citées (ministres, président…) sont le **sujet** de l'opinion |
| ids, `url`, dates, `parent_id`, `depth`, rubrique | **inchangés** | relier les annotations, re-collecter, reconstruire les fils (v2). Le corpus reste local (`data/` ignoré par git) |

## 3. Les choix qui comptent

**Le sel (`salt.py`).** Une chaîne aléatoire secrète, lue dans `ANONYMIZATION_SALT` (variable d'environnement ou `.env`).
- même sel ⇒ même pseudo pour un auteur, d'un corpus à l'autre (D1, D3, collectes 2026) ;
- sel perdu ⇒ les nouveaux pseudos ne correspondent plus aux anciens ;
- sel divulgué ⇒ quelqu'un qui a une liste de noms peut recalculer les pseudos. **Il se garde comme un mot de passe.**
- L'**empreinte du sel** (8 hexa, dans `report.json`) permet de vérifier que deux corpus ont le même sel, sans le révéler.

**HMAC plutôt que `sha256(sel + nom)` (`pseudonym.py`).** HMAC est la construction standard d'« empreinte avec clé » :
elle ne dépend pas de la façon dont on colle le sel et le nom, et c'est ce qu'attend un relecteur sécurité.
Le nom est **normalisé** avant (espaces, casse) : « Jean Fictif » = « jean  fictif ». Les accents comptent (« Kabore » ≠ « Kaboré »).

**Les règles `[PSEUDO]` (`scrub.py`, classe `NameMasker`).** 72 % des pseudos sont un seul mot, et beaucoup sont des mots
ordinaires ou des noms de personnalités. Les remplacer partout détruirait le sens : un pseudo « Merci » ferait disparaître
tous les « merci », un pseudo « Kaboré » effacerait le président dont parle l'article. Un pseudo du fil n'est donc masqué que s'il :
1. fait au moins 3 caractères ;
2. **n'apparaît pas dans l'article** (titre + texte) — sinon c'est probablement le sujet ;
3. **n'est pas un mot courant** : ni dans `COMMON_WORDS`, ni (pseudo d'un mot) présent dans ≥ 1 % des articles du corpus.
   Pseudos réellement épargnés sur D3 : « lui », « merci », « sagesse », « juste », « citoyen », « vérité », « mpp », « compaore », « kaboré »…

Effet mesuré sur D3 : 367 commentaires contiennent un pseudo du fil → 194 masqués, le reste correspond aux exceptions ci-dessus.
Le seuil de 1 % n'a de sens qu'avec ≥ 200 articles : pour un petit corpus, passer `--reference` (voir §5).

**L'audit (`audit.py`).** Il relit la **sortie**, indépendamment du pipeline, et compte : auteurs non pseudonymisés,
e-mails et téléphones encore détectables, noms d'auteur de plusieurs mots encore présents. Un seul compte non nul ⇒
code retour 1 et message « ne pas utiliser cette sortie ».

## 4. Lire le code dans cet ordre

| Fichier | À regarder |
|---|---|
| `src/fasopulse_anonymizer/salt.py` | `load_salt()` : d'où vient le sel, pourquoi l'exemple de `.env.example` est refusé |
| `src/fasopulse_anonymizer/pseudonym.py` | `pseudonymize()` (3 lignes utiles), `is_pseudonym()` (évite de hacher deux fois) |
| `src/fasopulse_anonymizer/scrub.py` | les 3 regex de coordonnées, puis `NameMasker.maskable()` = les règles §3 |
| `src/fasopulse_anonymizer/pipeline.py` | `anonymize_corpus()` : la boucle post → commentaires, ce qui change et ce qui ne change pas |
| `src/fasopulse_anonymizer/audit.py` | `audit()` : la vérification indépendante |
| `src/fasopulse_anonymizer/cli.py` | `main()` : lecture, écriture, rapport, codes retour |
| `tests/test_scrub.py` | les cas limites, lisibles comme une spécification (« 1 500 000 FCFA » n'est pas un téléphone, etc.) |

## 5. Lancer

**Une seule fois** : créer le sel.
```powershell
Copy-Item .env.example .env                                  # si .env n'existe pas encore
python -c "import secrets; print(secrets.token_hex(32))"     # copier la valeur affichée
# puis, dans .env :  ANONYMIZATION_SALT=<valeur copiée>
pip install -e services/anonymizer
```
Sauvegardez ce sel hors du dépôt (gestionnaire de mots de passe) : le perdre change tous les pseudos.

**À chaque corpus** :
```powershell
python -m fasopulse_anonymizer data/raw/lefaso_20261028
# petit corpus : s'appuyer sur un grand corpus pour reconnaître les mots courants
python -m fasopulse_anonymizer data/raw/lefaso_20261027 --reference data/raw/lefaso_20261028
```
L'original n'est jamais modifié (sortie = entrée refusée).

## 6. Vérifier

Le terminal et `report.json` ne contiennent que des comptes :
```
40 posts, 61 commentaires → data\anonymized\lefaso_20261027
auteurs distincts pseudonymisés : 32 ; commentaires anonymes : 4
remplacements : [EMAIL] 0, [URL] 4, [TEL] 0, [PSEUDO] 21 (19 commentaires modifiés)
empreinte du sel : xxxxxxxx (doit rester la même pour tous vos corpus)
audit : OK (aucune fuite détectée)
```
Si l'empreinte change d'un corpus à l'autre, le sel a changé : les pseudos ne sont plus comparables.

## 7. Limites connues

- **Personnes privées non commentatrices** (« mon voisin Issa ») : non détectées (il faudrait un modèle de reconnaissance d'entités nommées).
- **Signatures par initiales** (« Cordialement, B.O. ») : non détectées.
- **Pseudo rare mais mot ordinaire** dans un petit corpus : peut être masqué à tort (mesuré : 2 cas sur 21 dans la collecte de test de 40 articles) → `--reference`.
- **Ré-identification par la source** : les ids et URL d'articles sont conservés ; avec le texte d'un commentaire, on retrouve la page publique.
  Acceptable tant que le corpus reste local ; une **publication** exigerait de hacher les ids, retirer les URL et relire un échantillon à la main.

## 8. Modifier

- Ajouter un mot courant : `COMMON_WORDS` dans `scrub.py`, puis un cas dans `tests/test_scrub.py::test_keeps_common_words`.
- Ajouter un type de coordonnée : une regex + un tag dans `scrub_contacts()`, un compteur, puis l'ajouter à `audit()`.
- Tests : `python -m unittest discover -s services/anonymizer/tests -t services/anonymizer` (données inventées ;
  les adresses e-mail de test sont construites à l'exécution pour que `check_repo` reste vert).
