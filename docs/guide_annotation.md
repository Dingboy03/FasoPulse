# Guide d'annotation FasoPulse

Version 1 — 2026-10-28. À relire avant chaque session. Les exemples sont **inventés**.
Toute règle ajoutée pendant la calibration est datée dans le § 7.

## 1. Ce qu'on annote

Pour chaque commentaire d'un article : **une position** (obligatoire) et **deux cases** (facultatives).

| Touche | Position | En une phrase |
|---|---|---|
| `1` | **Favorable** | le commentaire **soutient** la cible |
| `2` | **Défavorable** | le commentaire **s'oppose** à la cible |
| `3` | **Neutre** | il parle du sujet **sans prendre position** |
| `4` | **Hors-sujet** | il ne parle **pas** du sujet de l'article |
| `I` | ironie | le sens littéral est contredit par le contexte |
| `T` | toxique | insulte, menace, appel à la violence, haine |

## 2. Avant les commentaires : la cible de l'article (touche `C`)

Écrire en une ligne **ce que « favorable » veut dire pour cet article**. C'est la référence de tous ses commentaires.

| Titre (inventé) | Cible |
|---|---|
| « Le gouvernement suspend la mesure X » | la suspension de la mesure X |
| « Le ministre Y défend son bilan » | le ministre Y / son bilan |
| « Les Étalons battus 2-0 » | l'équipe nationale (ou son entraîneur si l'article le vise) |
| « Une ONG dénonce les coupures d'eau » | la dénonciation de l'ONG (donc : critique de la gestion de l'eau) |

Article sans enjeu discutable (nécrologie, communiqué, avis de recrutement, simple agenda) :
cocher **Inexploitable** (touche `X`) — ses commentaires sont sautés.

## 3. Règles de décision, dans l'ordre

1. **Le commentaire parle-t-il du sujet de l'article ?** Non → **Hors-sujet**.
   Exemples : publicité, question sans rapport, débat entre commentateurs sur autre chose,
   remarque sur le site ou l'orthographe du journaliste.
2. **Prend-il position par rapport à la cible ?**
   - soutien, approbation, éloge, remerciement à l'acteur, « il fallait le faire » → **Favorable** ;
   - critique, rejet, colère, moquerie, inquiétude dirigée contre la cible → **Défavorable** ;
   - question de clarification, information factuelle, appel au calme sans parti, prière générale → **Neutre**.
3. **Positions mélangées** (« bonne idée mais mal appliquée ») : prendre ce qui **domine** ;
   vraiment à égalité → **Neutre**.
4. **Réponse à un autre commentaire** : l'outil affiche le parent (« ↳ en réponse à … »).
   On juge la position **par rapport à la cible de l'article**, en s'aidant du parent :
   « Tu as raison » sous un commentaire favorable → **Favorable** ;
   « Tu dis n'importe quoi » sous un commentaire favorable → **Défavorable** ;
   une dispute personnelle sans rapport avec la cible → **Hors-sujet** (+ toxique si insulte).
5. **Ironie** : on annote le **sens réel**, et on coche `I`.
   « Bravo, encore une réussite éclatante… » sous un échec → **Défavorable + ironie**.
   Simple exagération ou humour sans inversion du sens → pas d'ironie.
6. **Toxique** : insulte, menace, appel à la violence, mépris d'un groupe (ethnie, religion, région, sexe).
   Indépendant de la position : une critique dure **sans** insulte n'est pas toxique ;
   un soutien **avec** insulte envers l'opposant est **Favorable + toxique**.
7. **Langues** : mooré, dioula, fulfuldé, nouchi… Annoter si le sens est compris.
   Incompréhensible → **Neutre** (on ne peut pas inférer de position) ; ne jamais deviner.
8. **Ne pas annoter l'auteur** : ignorer ce qu'on croit savoir de la personne ; seul le texte compte.
   `[PSEUDO]`, `[EMAIL]`, `[URL]`, `[TEL]` sont des masquages d'anonymisation : les ignorer.

## 4. Cas fréquents

| Commentaire (inventé) | Annotation | Pourquoi |
|---|---|---|
| « Merci au ministre pour cette décision. » | Favorable | remerciement à l'acteur |
| « Encore des promesses, on attend les actes. » | Défavorable | scepticisme dirigé contre la cible |
| « Quelqu'un a le texte complet du décret ? » | Neutre | question sur le sujet, sans position |
| « Que Dieu protège le Faso. » | Neutre | vœu général, pas de position sur la cible |
| « Vous êtes des incapables, dégagez ! » | Défavorable + toxique | opposition + insulte |
| « Ah oui, quelle brillante idée… » (sous une mesure critiquée) | Défavorable + ironie | sens inversé |
| « Où peut-on acheter des billets pour le match ? » (article politique) | Hors-sujet | autre sujet |

## 5. Test gelé (bandeau orange)

- Annoter **à l'aveugle** : aucune aide, aucune suggestion, ne pas revenir sur ses choix pour « équilibrer ».
- Ne pas discuter des articles du test avec un second annotateur avant qu'il ait fini.

## 6. Rythme et qualité

- Sessions de **45 à 60 minutes**, puis pause : la qualité chute au-delà.
- En cas de doute, relire la cible puis le parent ; si le doute persiste, choisir et **noter le cas** dans le § 7
  à la fin de la session (texte reformulé, jamais copié).
- Les 100 premiers commentaires servent de **calibration** : relire ce guide ensuite et compléter le § 7.

## 7. Journal des règles ajoutées

| Date | Cas (reformulé) | Règle |
|---|---|---|
| | | |
