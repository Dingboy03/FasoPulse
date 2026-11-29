"""Tests de la logique métier ``analyze()`` (``service.py``).

Contrat de réponse exact (clés et ordre des labels), agrégation **PCC**
(``percentages`` = moyenne des probabilités, distincte de ``counts / total``),
avertissements (échantillon faible, v2→v1, vides ignorés), cas dégénérés
(aucun commentaire, tout hors-sujet), confiance (`low_confidence_share`, borne
stricte à 0,5), désalignement du prédicteur et texte **exact** de
l'avertissement « hors sujet » (T14) : messages sans aucun texte.

Tous les textes ci-dessous sont **100 % inventés**.
"""
import json
import re
import unittest
from pathlib import Path

from fasopulse_common import EmptyDistributionError, ThreadError, soft_distribution
from fasopulse_inference import LABELS, EmptyAnalysisError, FakePredictor, analyze
from fasopulse_inference.predictor import Prediction
from fasopulse_inference.service import (
    AVERT_ECHANTILLON,
    AVERT_HORS_SUJET,
    AVERT_SANS_FIL,
    POST_ID_RECEPTION,
)

#: Texte exact attendu de l'avertissement « hors sujet » (T14). Recopié
#: **volontairement** : toute reformulation de la constante doit être relue,
#: pas seulement suivie d'un test qui la cite par son nom.
TEXTE_AVERT_HORS_SUJET = (
    "aucun commentaire n'a une position la plus probable sur le sujet : "
    "percentages_on_topic indisponible"
)


class Espion(FakePredictor):
    """``FakePredictor`` qui note les entrées reçues (id, version, contexte)."""

    def __init__(self, version: str = "v1") -> None:
        super().__init__(version=version)
        self.reçues = []

    def predict(self, inputs):
        self.reçues.extend(inputs)
        return super().predict(inputs)


class PredicteurProbas:
    """Prédicteur ad hoc (classe de test) : pour l'entrée ``i`` il renvoie la
    distribution ``i° mod len(distributions)`` de la liste donnée. Le texte
    des commentaires n'est **pas** consulté (aucun mot-clé, aucun aléa)."""

    def __init__(self, distributions: list[dict[str, float]], version: str = "v1") -> None:
        self.distributions = list(distributions)
        self.run_id = "essai-probas"
        self.version = version

    def predict(self, inputs) -> list[Prediction]:
        sorties = []
        for indice in range(len(inputs)):
            probas = self.distributions[indice % len(self.distributions)]
            sorties.append(
                Prediction(position=max(probas, key=probas.__getitem__), probs=dict(probas))
            )
        return sorties


class PredicteurProbasChoisies:
    """Prédicteur ad hoc : position et probabilités **explicites** (jamais déduites du texte).

    Chaque entrée reçoit le couple ``(position, probabilités)`` de la liste,
    en cycle. Cela permet de contrôler exactement les masses PCC, y compris un
    cas volontairement incohérent (position indiquée ≠ probabilité maximale)
    pour prouver que ``counts`` suit la position et que la règle du
    ``null`` est décidée sur ``counts``.
    """

    run_id = "essai-probas-choisies"
    version = "v1"

    def __init__(self, choix: list[tuple[str, dict[str, float]]]) -> None:
        self.choix = list(choix)

    def predict(self, inputs) -> list[Prediction]:
        sorties = []
        for indice in range(len(inputs)):
            position, probas = self.choix[indice % len(self.choix)]
            sorties.append(Prediction(position=position, probs=dict(probas)))
        return sorties


class ConfianceTests(unittest.TestCase):
    """``confidence.low_confidence_share`` : part des probabilités max < 0,5
    (borne stricte : une probabilité max de 0,5 exactement n'est PAS faible).
    Testé avec un prédicteur ad hoc à probabilités contrôlées."""

    P_FAIBLE = {"favorable": 0.4, "defavorable": 0.3, "neutre": 0.2, "hors_sujet": 0.1}
    P_CONFIANT = {"favorable": 0.6, "defavorable": 0.2, "neutre": 0.1, "hors_sujet": 0.1}
    P_LIMITE = {"favorable": 0.5, "defavorable": 0.2, "neutre": 0.2, "hors_sujet": 0.1}

    def test_toutes_les_probas_max_a_04_part_un(self):
        # proba max 0,4 : toutes les prédictions sont « peu confiantes ».
        dix = [{"text": "Commentaire d'essai générique"} for _ in range(10)]
        reponse = analyze(PredicteurProbas([self.P_FAIBLE]), "Titre d'essai", dix)
        self.assertEqual(reponse["confidence"]["low_confidence_share"], 1.0)
        self.assertAlmostEqual(reponse["confidence"]["mean_max_prob"], 0.4, delta=1e-6)

    def test_probas_mixtes_04_et_06_part_05(self):
        # dix commentaires : cinq à proba max 0,4, cinq à 0,6 → moitié faible.
        dix = [{"text": "Commentaire d'essai générique"} for _ in range(10)]
        reponse = analyze(
            PredicteurProbas([self.P_FAIBLE, self.P_CONFIANT]), "Titre d'essai", dix
        )
        self.assertEqual(reponse["confidence"]["low_confidence_share"], 0.5)

    def test_borne_stricte_proba_max_exactement_05_non_faible(self):
        # proba max de 0,5 exactement : la borne est stricte (< 0,5), donc
        # aucune de ces prédictions ne compte comme peu confiante.
        dix = [{"text": "Commentaire d'essai générique"} for _ in range(10)]
        reponse = analyze(PredicteurProbas([self.P_LIMITE]), "Titre d'essai", dix)
        self.assertEqual(reponse["confidence"]["low_confidence_share"], 0.0)


class PredicteurDesaligne:
    """Prédicteur ad hoc (classe de test) qui viole le protocole ``Predictor`` :
    ``predict`` renvoie un nombre de prédictions différent du nombre d'entrées
    (``decalage`` prédiction en trop si positif, en moins si négatif)."""

    run_id = "essai-desaligne"
    version = "v1"

    def __init__(self, decalage: int) -> None:
        self.decalage = decalage

    def predict(self, inputs) -> list[Prediction]:
        probas = {"favorable": 0.7, "defavorable": 0.1, "neutre": 0.1, "hors_sujet": 0.1}
        n = len(inputs) + self.decalage
        return [Prediction(position="favorable", probs=dict(probas)) for _ in range(n)]


class AlignementPredicteurTests(unittest.TestCase):
    """Prédicteur désaligné (≠ nombre d'entrées) : ``analyze`` lève
    ``ValueError`` au lieu d'agréger des prédictions décalées (service.py,
    contrôle d'alignement du protocole)."""

    TROIS = [
        {"text": "Bravo pour la décision"},
        {"text": "Non, contre cette mesure"},
        {"text": "Merci pour la précision"},
    ]

    def test_prediction_manquante_leve(self):
        with self.assertRaises(ValueError) as ctx:
            analyze(PredicteurDesaligne(-1), "Titre d'essai", self.TROIS)
        # le message cite les deux nombres, aucun texte ni id de commentaire
        self.assertIn("2 prédictions pour 3 entrées", str(ctx.exception))

    def test_prediction_en_trop_leve(self):
        with self.assertRaises(ValueError) as ctx:
            analyze(PredicteurDesaligne(+1), "Titre d'essai", self.TROIS)
        self.assertIn("4 prédictions pour 3 entrées", str(ctx.exception))

    def test_message_sans_texte_de_commentaire(self):
        with self.assertRaises(ValueError) as ctx:
            analyze(PredicteurDesaligne(-1), "TITRE-PIEGE", [{"text": "TEXTE-PIEGE-à-masquer"}])
        joint = str(ctx.exception)
        self.assertNotIn("TEXTE-PIEGE", joint)
        self.assertNotIn("TITRE-PIEGE", joint)


DIX_COMMENTAIRES = [
    {"text": "Bravo, entièrement d'accord avec la décision annoncée"},   # favorable
    {"text": "Non, je suis contre cette mesure"},                        # defavorable
    {"text": "Mesures absurdes, je refuse ce projet"},                   # defavorable
    {"text": "Quel est le calendrier des travaux annoncés ?"},           # neutre
    {"text": "Merci pour la précision sur ce point"},                    # neutre
    {"text": "Vente de forfaits, promo sur les services"},               # hors_sujet
    {"text": "Je soutiens entièrement la décision"},                     # favorable
    {"text": "Publicité : abonnements à prix réduit"},                   # hors_sujet
    {"text": "Excellent travail de l'équipe technique"},                 # favorable
    {"text": "Je note l'information diffusée"},                          # neutre
]


def analyser_avec(fake: FakePredictor, commentaires: list[dict], titre="Titre d'article inventé") -> dict:
    return analyze(fake, titre, commentaires)


class ContratAnalyzeTests(unittest.TestCase):
    """Réponse exacte : clés, ordre des labels, valeurs du contrat §4."""

    def test_contrat_complet_sur_dix_commentaires(self):
        reponse = analyser_avec(FakePredictor(), DIX_COMMENTAIRES)
        attendu = {
            "total": 10,
            "counts": {"favorable": 3, "defavorable": 2, "neutre": 3, "hors_sujet": 2},
            # PCC : masse par position (0,7 pour la position, 0,1 pour les
            # trois autres) → 2,8 / 2,2 / 2,8 / 2,2 sur 10.
            "percentages": {"favorable": 28.0, "defavorable": 22.0, "neutre": 28.0, "hors_sujet": 22.0},
            # mêmes masses, renormalisées sans hors_sujet (dénominateur 7,8).
            "percentages_on_topic": {"favorable": 35.9, "defavorable": 28.2, "neutre": 35.9},
            "ironie_rate": None,
            "toxique_rate": None,
            "confidence": {"mean_max_prob": 0.7, "low_confidence_share": 0.0},
            "model": {"run_id": "fake", "version": "v1"},
            "warnings": [],
        }
        self.assertEqual(reponse, attendu)

    def test_ordre_des_cles_renseignes(self):
        reponse = analyser_avec(FakePredictor(), DIX_COMMENTAIRES)
        self.assertEqual(
            list(reponse),
            [
                "total",
                "counts",
                "percentages",
                "percentages_on_topic",
                "ironie_rate",
                "toxique_rate",
                "confidence",
                "model",
                "warnings",
            ],
        )

    def test_ordre_des_labels_canonique(self):
        reponse = analyser_avec(FakePredictor(), DIX_COMMENTAIRES)
        self.assertEqual(list(reponse["counts"]), list(LABELS))
        self.assertEqual(list(reponse["percentages"]), list(LABELS))
        self.assertEqual(list(reponse["percentages_on_topic"]), list(LABELS[:3]))
        self.assertNotIn("hors_sujet", reponse["percentages_on_topic"])

    def test_somme_des_pourcentages_exacte(self):
        reponse = analyser_avec(FakePredictor(), DIX_COMMENTAIRES)
        self.assertEqual(sum(reponse["percentages"].values()), 100.0)
        self.assertEqual(sum(reponse["percentages_on_topic"].values()), 100.0)
        # Les pourcentages viennent des probabilités (0,7 pour la position, 0,1
        # pour les trois autres), pas des effectifs : moyenne par label,
        # recalculée depuis ``counts``. Ici les masses sont des dixièmes
        # exacts, l'arrondi par label coïncide avec le plus fort reste.
        attendu = {
            label: round(
                (
                    reponse["counts"][label] * 0.7
                    + (reponse["total"] - reponse["counts"][label]) * 0.1
                )
                / reponse["total"]
                * 100,
                1,
            )
            for label in LABELS
        }
        self.assertEqual(
            attendu,
            {"favorable": 28.0, "defavorable": 22.0, "neutre": 28.0, "hors_sujet": 22.0},
        )
        self.assertEqual(reponse["percentages"], attendu)
        # Et ce n'est pas le comptage (30 / 20 / 30 / 20) : CC et PCC diffèrent.
        self.assertNotEqual(
            reponse["percentages"],
            {"favorable": 30.0, "defavorable": 20.0, "neutre": 30.0, "hors_sujet": 20.0},
        )

    def test_arrondi_plus_fort_reste_sur_cas_tie(self):
        # 12 commentaires : favorables 3, défavorables 2, neutres 5, hors_sujet 2.
        # PCC : masses 3,0 / 2,4 / 4,2 / 2,4 (sur 12) → 25,0 / 20,0 / 35,0 / 20,0 ;
        # les trois labels du sujet (masses 3,0 / 2,4 / 4,2 sur 9,6) donnent
        # 31,3 / 25,0 / 43,7 après arrondi au plus fort reste.
        commentaires = [
            {"text": "Bravo pour la décision"},
            {"text": "Non, contre"},
            {"text": "Absurde, je refuse"},
            {"text": "Vente de forfaits"},
            {"text": "Je note l'information"},
            {"text": "Merci pour la précision"},
            {"text": "Excellent travail"},
            {"text": "Je soutiens la décision"},
            {"text": "Quel calendrier ?"},
            {"text": "Je note encore l'information"},
            {"text": "Vente de services"},
            {"text": "Merci pour l'éclairage"},
        ]
        reponse = analyser_avec(FakePredictor(), commentaires)
        self.assertEqual(
            reponse["percentages"],
            {"favorable": 25.0, "defavorable": 20.0, "neutre": 35.0, "hors_sujet": 20.0},
        )
        self.assertEqual(sum(reponse["percentages"].values()), 100.0)
        # renormalisation PCC des trois labels « sur le sujet »
        self.assertEqual(
            reponse["percentages_on_topic"],
            {"favorable": 31.3, "defavorable": 25.0, "neutre": 43.7},
        )
        self.assertEqual(sum(reponse["percentages_on_topic"].values()), 100.0)


class AgregationPCCTests(unittest.TestCase):
    """`percentages` = PCC (moyenne des probabilités), `counts` = CC inchangé.

    Prédicteur à probabilités choisies : les valeurs attendues sont calculées
    à la main dans les commentaires, jamais recopiées d'un résultat.
    """

    #: Trois commentaires. Masses : favorable 1,5 ; défavorable 0,5 ;
    #: neutre 0,5 ; hors_sujet 0,5 (total 3,0) → PCC 50,0 / 16,7 / 16,7 / 16,6
    #: (restes égaux départagés dans l'ordre canonique) alors que
    #: ``counts / total`` vaut 66,7 / 0 / 33,3 / 0.
    TROIS = [
        ("favorable", {"favorable": 0.5, "defavorable": 0.5, "neutre": 0.0, "hors_sujet": 0.0}),
        ("neutre", {"favorable": 0.0, "defavorable": 0.0, "neutre": 0.5, "hors_sujet": 0.5}),
        ("favorable", {"favorable": 1.0, "defavorable": 0.0, "neutre": 0.0, "hors_sujet": 0.0}),
    ]

    #: Dix commentaires, deux profils alternés (cinq chacun) : masses
    #: 3,0 / 3,0 / 2,0 / 2,0 sur 10 → 30 / 30 / 20 / 20 ; sur le sujet
    #: (dénominateur 8,0) → 37,5 / 37,5 / 25,0.
    DIX_MIXTES = [
        ("favorable", {"favorable": 0.4, "defavorable": 0.2, "neutre": 0.2, "hors_sujet": 0.2}),
        ("defavorable", {"favorable": 0.2, "defavorable": 0.4, "neutre": 0.2, "hors_sujet": 0.2}),
    ]

    #: Quatre commentaires, masses PCC égales (1,0 sur chacune des quatre
    #: positions, total 4,0) alors que **deux** positions majoritaires
    #: seulement (favorable ×2, défavorable ×2, aucun neutre, aucun
    #: hors_sujet) : CC et PCC diffèrent. Sur le sujet, 1,0 / 1,0 / 1,0 →
    #: 33,33… % par label ; une unité à distribuer, restes égaux → ordre
    #: canonique des positions (favorable).
    QUATRE_MASSES_EGALES = [
        ("favorable", {"favorable": 0.35, "defavorable": 0.15, "neutre": 0.25, "hors_sujet": 0.25}),
        ("defavorable", {"favorable": 0.15, "defavorable": 0.35, "neutre": 0.25, "hors_sujet": 0.25}),
        ("favorable", {"favorable": 0.35, "defavorable": 0.15, "neutre": 0.25, "hors_sujet": 0.25}),
        ("defavorable", {"favorable": 0.15, "defavorable": 0.35, "neutre": 0.25, "hors_sujet": 0.25}),
    ]

    #: Positions volontairement incohérentes avec les probabilités (position
    #: ``hors_sujet``, probabilité maximale ``favorable``) : les masses PCC
    #: « sur le sujet » valent 2,7 pour trois commentaires, mais aucun n'a sa
    #: position la plus probable sur le sujet. Sert à prouver que la règle du
    #: ``null`` est décidée sur ``counts``, pas sur les masses PCC.
    HORS_SUJET_AVEC_MASSE = [
        ("hors_sujet", {"favorable": 0.4, "defavorable": 0.3, "neutre": 0.2, "hors_sujet": 0.1}),
    ]

    @staticmethod
    def textes(nombre: int) -> list[dict]:
        return [{"text": f"Commentaire d'essai numéro {indice}"} for indice in range(nombre)]

    def test_pcc_est_la_moyenne_des_probabilites(self):
        reponse = analyze(PredicteurProbasChoisies(self.TROIS), "Titre d'essai", self.textes(3))
        self.assertEqual(
            reponse["counts"],
            {"favorable": 2, "defavorable": 0, "neutre": 1, "hors_sujet": 0},
        )
        self.assertEqual(reponse["total"], 3)
        self.assertEqual(
            reponse["percentages"],
            {"favorable": 50.0, "defavorable": 16.7, "neutre": 16.7, "hors_sujet": 16.6},
        )
        self.assertEqual(sum(reponse["percentages"].values()), 100.0)

    def test_percentages_differents_de_counts_sur_total(self):
        # Cas construit : deux commentaires sur trois disent « favorable »,
        # un « neutre », aucun « hors_sujet » ; la moyenne des probabilités
        # donne pourtant 16,6 % au hors_sujet et 50 % au favorable.
        reponse = analyze(PredicteurProbasChoisies(self.TROIS), "Titre d'essai", self.textes(3))
        compte = {label: round(100 * n / reponse["total"], 1) for label, n in reponse["counts"].items()}
        self.assertEqual(
            compte,
            {"favorable": 66.7, "defavorable": 0.0, "neutre": 33.3, "hors_sujet": 0.0},
        )
        self.assertNotEqual(reponse["percentages"], compte)
        self.assertEqual(reponse["counts"]["hors_sujet"], 0)
        self.assertEqual(reponse["percentages"]["hors_sujet"], 16.6)
        self.assertEqual(reponse["percentages"]["favorable"], 50.0)

    def test_percentages_on_topic_renormalises_sans_hors_sujet(self):
        reponse = analyze(PredicteurProbasChoisies(self.TROIS), "Titre d'essai", self.textes(3))
        # masses sur le sujet : 1,5 / 0,5 / 0,5 (dénominateur 2,5)
        self.assertEqual(
            reponse["percentages_on_topic"],
            {"favorable": 60.0, "defavorable": 20.0, "neutre": 20.0},
        )
        self.assertNotIn("hors_sujet", reponse["percentages_on_topic"])
        self.assertEqual(sum(reponse["percentages_on_topic"].values()), 100.0)
        # ce n'est pas la renormalisation des pourcentages à 4 labels (50/16,7/16,7)
        self.assertNotEqual(
            list(reponse["percentages_on_topic"].values()),
            [reponse["percentages"][label] for label in LABELS[:3]],
        )

    def test_echantillon_mixte_arrondi_et_renormalisation(self):
        cinq_de_chaque = self.DIX_MIXTES * 5
        reponse = analyze(PredicteurProbasChoisies(cinq_de_chaque), "Titre d'essai", self.textes(10))
        self.assertEqual(
            reponse["counts"],
            {"favorable": 5, "defavorable": 5, "neutre": 0, "hors_sujet": 0},
        )
        self.assertEqual(
            reponse["percentages"],
            {"favorable": 30.0, "defavorable": 30.0, "neutre": 20.0, "hors_sujet": 20.0},
        )
        self.assertEqual(sum(reponse["percentages"].values()), 100.0)
        self.assertEqual(
            reponse["percentages_on_topic"],
            {"favorable": 37.5, "defavorable": 37.5, "neutre": 25.0},
        )
        self.assertEqual(sum(reponse["percentages_on_topic"].values()), 100.0)
        # PCC ≠ CC : 50 / 50 / 0 sur le sujet en comptage.
        self.assertEqual(reponse["percentages"]["neutre"], 20.0)
        self.assertEqual(reponse["counts"]["neutre"], 0)

    def test_plus_fort_reste_sur_restes_egaux(self):
        # Masses PCC 1,0 / 1,0 / 1,0 / 1,0 (25 % chacune) mais positions
        # majoritaires 2 / 2 / 0 / 0 : CC donnerait 50 / 50 / 0 / 0. Sur le
        # sujet, 1,0 / 1,0 / 1,0 → 33,33… %, une unité à distribuer, restes
        # égaux → favorable (première position canonique).
        reponse = analyze(PredicteurProbasChoisies(self.QUATRE_MASSES_EGALES), "Titre d'essai", self.textes(4))
        self.assertEqual(
            reponse["counts"],
            {"favorable": 2, "defavorable": 2, "neutre": 0, "hors_sujet": 0},
        )
        self.assertEqual(
            reponse["percentages"],
            {"favorable": 25.0, "defavorable": 25.0, "neutre": 25.0, "hors_sujet": 25.0},
        )
        self.assertEqual(sum(reponse["percentages"].values()), 100.0)
        self.assertEqual(
            reponse["percentages_on_topic"],
            {"favorable": 33.4, "defavorable": 33.3, "neutre": 33.3},
        )
        self.assertEqual(sum(reponse["percentages_on_topic"].values()), 100.0)
        # Discriminant pour T13 : le comptage donnerait 50 / 50 / 0 (le neutre
        # disparaît) alors que les masses PCC lui gardent 25,0 % / 33,3 %.
        self.assertEqual(reponse["percentages"]["neutre"], 25.0)
        self.assertNotEqual(
            reponse["percentages"],
            {"favorable": 50.0, "defavorable": 50.0, "neutre": 0.0, "hors_sujet": 0.0},
        )

    def test_null_sur_counts_malgre_des_masses_pcc_sur_le_sujet(self):
        # Toutes les positions les plus probables sont ``hors_sujet`` mais les
        # probabilités portent de la masse sur le sujet (2,7 pour 3
        # commentaires) : la règle reste décidée sur ``counts`` → ``null``.
        reponse = analyze(
            PredicteurProbasChoisies(self.HORS_SUJET_AVEC_MASSE), "Titre d'essai", self.textes(3)
        )
        # counts suit la position indiquée (aucune masse PCC ne le fait changer).
        self.assertEqual(
            reponse["counts"],
            {"favorable": 0, "defavorable": 0, "neutre": 0, "hors_sujet": 3},
        )
        # masses PCC : 1,2 / 0,9 / 0,6 / 0,3 → 40 / 30 / 20 / 10.
        self.assertEqual(
            reponse["percentages"],
            {"favorable": 40.0, "defavorable": 30.0, "neutre": 20.0, "hors_sujet": 10.0},
        )
        # Les masses « sur le sujet » existent (2,7), mais la règle est
        # décidée sur counts : null + avertissement, aucun chiffre inventé.
        self.assertIsNone(reponse["percentages_on_topic"])
        self.assertIn(AVERT_HORS_SUJET, reponse["warnings"])
        # Texte exact : il parle de la position la plus probable (counts), pas
        # des pourcentages PCC — sinon il contredirait les masses ci-dessus.
        self.assertIn(TEXTE_AVERT_HORS_SUJET, reponse["warnings"])

    def test_positions_sur_le_sujet_sans_masse_pcc_leve(self):
        # Prédicteur incohérent : position « favorable » mais probabilités
        # entièrement hors_sujet → aucune masse sur le sujet. Aucun pourcentage
        # n'est inventé ; le message ne contient aucun texte de commentaire.
        incoherent = [
            ("favorable", {"favorable": 0.0, "defavorable": 0.0, "neutre": 0.0, "hors_sujet": 1.0}),
        ]
        with self.assertRaises(EmptyDistributionError) as ctx:
            analyze(
                PredicteurProbasChoisies(incoherent),
                "TITRE-PIEGE",
                [{"text": "TEXTE-PIEGE-à-masquer"}],
            )
        self.assertNotIn("TEXTE-PIEGE", str(ctx.exception))
        self.assertNotIn("TITRE-PIEGE", str(ctx.exception))


class _PredictionBrute:
    """Objet minimal hors protocole : ``position`` valide, ``probs`` incomplètes."""

    position = "favorable"
    probs = {"favorable": 1.0}


class PredicteurProbsIncompletes:
    """Prédicteur qui viole le contrat ``Prediction.probs`` (trois labels manquants)."""

    run_id = "essai-probs-incompletes"
    version = "v1"

    def predict(self, inputs) -> list[_PredictionBrute]:
        return [_PredictionBrute() for _ in inputs]


class ProbsInvalidesTests(unittest.TestCase):
    """``percentages`` passe par ``soft_distribution`` : probs invalides → erreur claire."""

    def test_probs_incompletes_levent_sans_texte(self):
        with self.assertRaises(ValueError) as ctx:
            analyze(
                PredicteurProbsIncompletes(),
                "TITRE-PIEGE",
                [{"text": "TEXTE-PIEGE-à-masquer"}],
            )
        # message de fasopulse_common : cite le champ, jamais un texte reçu
        self.assertIn("probas", str(ctx.exception))
        self.assertNotIn("TEXTE-PIEGE", str(ctx.exception))
        self.assertNotIn("TITRE-PIEGE", str(ctx.exception))


class ReadmePccTests(unittest.TestCase):
    """README §4 : PCC expliqué, exemple JSON cohérent avec ses ``counts``."""

    CHEMIN = Path(__file__).resolve().parents[1] / "README.md"

    def setUp(self):
        self.texte = self.CHEMIN.read_text(encoding="utf-8")
        # Les retours à la ligne du Markdown ne changent pas le sens.
        self.plat = " ".join(self.texte.split())

    def section_4(self) -> str:
        """Texte du seul §4 (du titre au titre suivant), espaces normalisés."""
        debut = self.texte.index("## 4.")
        fin = self.texte.index("## 5.")
        return " ".join(self.texte[debut:fin].split())

    def test_section_4_explique_pcc_et_cc(self):
        section = self.section_4()
        for attendu in (
            "PCC",
            "moyenne des probabilités",
            "la position **la plus probable**",
            "docs/DECISIONS.md",
            "`percentages` ≠ `counts / total`",
        ):
            self.assertIn(attendu, section)
        # Aucune affirmation contraire (le mot « comptage » reste licite pour
        # décrire CC ; c'est l'assimilation de ``percentages`` au comptage qui
        # est interdite).
        for contradictoire in (
            "`percentages` égale `counts / total`",
            "`percentages` = `counts / total`",
            "`percentages` est le résultat du comptage",
            "`percentages` issu du comptage",
        ):
            self.assertNotIn(contradictoire, section)

    def exemple(self) -> dict:
        section = re.search(r"## 4\..*?```json\n(.*?)```", self.texte, re.DOTALL)
        self.assertIsNotNone(section, "bloc JSON du §4 introuvable")
        return json.loads(section.group(1))

    def test_exemple_json_coherent_avec_ses_counts(self):
        exemple = self.exemple()
        # clés et ordre du contrat inchangés
        self.assertEqual(
            list(exemple),
            [
                "total",
                "counts",
                "percentages",
                "percentages_on_topic",
                "ironie_rate",
                "toxique_rate",
                "confidence",
                "model",
                "warnings",
            ],
        )
        self.assertEqual(sum(exemple["counts"].values()), exemple["total"])
        self.assertEqual(sum(exemple["percentages"].values()), 100.0)
        self.assertEqual(sum(exemple["percentages_on_topic"].values()), 100.0)
        self.assertNotIn("hors_sujet", exemple["percentages_on_topic"])
        # L'exemple illustre PCC ≠ counts / total (sinon il induirait en erreur).
        simple = {
            label: round(100 * n / exemple["total"], 1)
            for label, n in exemple["counts"].items()
        }
        self.assertNotEqual(exemple["percentages"], simple)
        # Cohérence des masses : « sur le sujet » = 4 labels renormalisés.
        reste = 100.0 - exemple["percentages"]["hors_sujet"]
        for label, valeur in exemple["percentages_on_topic"].items():
            self.assertAlmostEqual(
                valeur, exemple["percentages"][label] * 100.0 / reste, delta=0.05
            )

    def test_exemple_json_recalcule_depuis_les_counts(self):
        # Le §4 annonce le profil « 0,7 pour la position, 0,1 pour les trois
        # autres » : on reconstruit les 120 prédictions depuis les ``counts``
        # de l'exemple et on recalcule les pourcentages avec la fonction
        # officielle. L'exemple doit tomber exactement sur ces valeurs.
        exemple = self.exemple()
        probabilites = []
        for label, effectif in exemple["counts"].items():
            probabilites.extend(
                {position: (0.7 if position == label else 0.1) for position in LABELS}
                for _ in range(effectif)
            )
        self.assertEqual(len(probabilites), exemple["total"])
        masses = soft_distribution(probabilites)
        self.assertEqual(
            exemple["percentages"],
            {position.value: valeur for position, valeur in masses.percentages().items()},
        )
        self.assertEqual(
            exemple["percentages_on_topic"],
            {
                position.value: valeur
                for position, valeur in masses.percentages(LABELS[:3]).items()
            },
        )
        # Valeurs attendues, écrites explicitement (exemple non trompeur).
        self.assertEqual(
            exemple["percentages"],
            {"favorable": 30.0, "defavorable": 37.5, "neutre": 17.5, "hors_sujet": 15.0},
        )
        self.assertEqual(
            exemple["percentages_on_topic"],
            {"favorable": 35.3, "defavorable": 44.1, "neutre": 20.6},
        )


class AvertissementTests(unittest.TestCase):
    """Avertissements : échantillon faible, commentaires vides ignorés."""

    def test_echantillon_faible(self):
        # trois commentaires suffisent à déclencher l'avertissement échantillon.
        commentaires = [
            {"text": "Bravo pour la décision"},
            {"text": "Non, contre cette mesure"},
            {"text": "Merci pour la précision"},
        ]
        reponse = analyser_avec(FakePredictor(), commentaires)
        self.assertEqual(reponse["warnings"], [AVERT_ECHANTILLON])
        self.assertEqual(reponse["total"], 3)

    def test_sans_avertissement_echantillon(self):
        reponse = analyser_avec(FakePredictor(), DIX_COMMENTAIRES)
        self.assertNotIn(AVERT_ECHANTILLON, reponse["warnings"])

    def test_commentaires_vides_ignores(self):
        commentaires = DIX_COMMENTAIRES + [{"text": "   "}, {"text": ""}, {"text": "\t\n"}]
        reponse = analyser_avec(FakePredictor(), commentaires)
        self.assertEqual(reponse["total"], 10)
        self.assertIn("3 commentaires vides ignorés", reponse["warnings"])

    def test_dix_commentaires_sans_avertissement(self):
        reponse = analyser_avec(FakePredictor(), DIX_COMMENTAIRES)
        self.assertEqual(reponse["total"], 10)
        self.assertEqual(reponse["warnings"], [])


class AvertissementHorsSujetTests(unittest.TestCase):
    """Texte exact de ``AVERT_HORS_SUJET`` (T14).

    Depuis T13, ``percentages_on_topic`` peut être ``null`` alors que des
    masses PCC restent sur le sujet : l'avertissement doit donc parler de la
    **position la plus probable** (``counts``), pas des pourcentages PCC.
    """

    def test_texte_exact_de_la_constante(self):
        self.assertEqual(AVERT_HORS_SUJET, TEXTE_AVERT_HORS_SUJET)

    def test_texte_ne_generalise_pas_a_tous_les_commentaires(self):
        # L'ancienne formulation « tous les commentaires sont hors_sujet »
        # contredirait les masses PCC ; elle ne doit pas revenir.
        self.assertNotIn("tous les commentaires", AVERT_HORS_SUJET)
        self.assertIn("position la plus probable", AVERT_HORS_SUJET)
        self.assertIn("percentages_on_topic indisponible", AVERT_HORS_SUJET)


class IronieToxiqueTests(unittest.TestCase):
    """Taux ironie/toxique : moyenne des probabilités parmi les commentaires
    où le modèle prédit l'attribut (les ``None`` en sont exclus) ; ``null``
    si l'attribut n'est prédit nulle part."""

    def test_taux_ironie_toxique(self):
        commentaires = [
            {"text": "Entièrement d'accord, ironique quand on y réfléchit"},  # ironie 0,85
            {"text": "Insulte gratuite, débile"},                             # toxique 0,90
        ]
        reponse = analyser_avec(FakePredictor(), commentaires)
        self.assertAlmostEqual(reponse["ironie_rate"], 0.85, delta=1e-3)
        self.assertAlmostEqual(reponse["toxique_rate"], 0.9, delta=1e-3)

    def test_taux_nuls_sans_mot_cle(self):
        reponse = analyser_avec(FakePredictor(), DIX_COMMENTAIRES)
        self.assertIsNone(reponse["ironie_rate"])
        self.assertIsNone(reponse["toxique_rate"])


class RepliV2Tests(unittest.TestCase):
    """Modèle v2 : repli v1 sur un post plat, avec avertissement (§4)."""

    def test_v2_sur_post_plat_replie_avec_avertissement(self):
        predicteur = Espion(version="v2")
        reponse = analyser_avec(predicteur, DIX_COMMENTAIRES)
        self.assertIn(AVERT_SANS_FIL, reponse["warnings"])
        self.assertEqual(reponse["model"]["version"], "v2")  # modèle chargé en v2
        self.assertEqual([e.version.value for e in predicteur.reçues], ["v1"] * 10)

    def test_v2_sur_post_nested_sans_avertissement(self):
        predicteur = Espion(version="v2")
        commentaires = [
            {"id": "p1", "text": "Bravo pour la décision"},
            {"id": "e1", "text": "Non, contre", "parent_id": "p1"},
            {"id": "e2", "text": "Je refuse aussi", "parent_id": "p1"},
            {"id": "e3", "text": "Excellent travail", "parent_id": "e1"},
            {"text": "Merci pour la précision"},
        ]
        reponse = analyser_avec(predicteur, commentaires)
        self.assertNotIn(AVERT_SANS_FIL, reponse["warnings"])
        self.assertEqual([e.version.value for e in predicteur.reçues], ["v2"] * 5)
        # en v2, un enfant expose le texte de son parent en second contexte
        deuxieme = predicteur.reçues[1]  # e1 : parent = p1
        self.assertTrue(deuxieme.has_parent)
        self.assertEqual(len(deuxieme.context_parts), 2)
        # en v2, un enfant porte le texte de son parent en second contexte
        self.assertEqual(deuxieme.context_parts[1], "Bravo pour la décision")
        # e3 : parent = e1 (« Non, contre »)
        self.assertEqual(predicteur.reçues[3].context_parts[1], "Non, contre")

    def test_v1_sur_post_nested(self):
        predicteur = Espion(version="v1")
        commentaires = [
            {"id": "p1", "text": "Bravo"},
            {"id": "e1", "text": "Non, contre", "parent_id": "p1"},
        ]
        reponse = analyser_avec(predicteur, commentaires)
        self.assertEqual([e.version.value for e in predicteur.reçues], ["v1"] * 2)
        self.assertFalse(predicteur.reçues[1].has_parent)


class CasDegeneresTests(unittest.TestCase):
    """Aucun commentaire exploitable / tout hors-sujet : comportements figés."""

    def test_aucun_commentaire_leve(self):
        with self.assertRaises(EmptyAnalysisError):
            analyser_avec(FakePredictor(), [])

    def test_tous_vides_levent(self):
        with self.assertRaises(EmptyAnalysisError):
            analyser_avec(FakePredictor(), [{"text": "  "}, {"text": ""}])

    def test_message_echec_sans_chiffre(self):
        # le message d'erreur ne contient aucun pourcentage ni aucun texte.
        with self.assertRaises(EmptyAnalysisError) as ctx:
            analyser_avec(FakePredictor(), [])
        message = str(ctx.exception)
        self.assertNotIn("%", message)
        self.assertNotIn("100", message)

    def test_tout_hors_sujet(self):
        commentaires = [{"text": f"Vente de forfaits n°{i}"} for i in range(12)]
        reponse = analyser_avec(FakePredictor(), commentaires)
        self.assertEqual(reponse["total"], 12)
        self.assertEqual(reponse["counts"]["hors_sujet"], 12)
        self.assertIsNone(reponse["percentages_on_topic"])
        self.assertIn(AVERT_HORS_SUJET, reponse["warnings"])
        self.assertIn(TEXTE_AVERT_HORS_SUJET, reponse["warnings"])
        # la distribution 4 labels reste publiée : masses PCC (0,7 hors_sujet,
        # 0,1 pour chacun des trois autres) → 70,0 / 10,0 / 10,0 / 10,0.
        self.assertEqual(reponse["percentages"]["hors_sujet"], 70.0)
        self.assertEqual(
            reponse["percentages"],
            {"favorable": 10.0, "defavorable": 10.0, "neutre": 10.0, "hors_sujet": 70.0},
        )


class FilPredictionTests(unittest.TestCase):
    """Fils imbriqués, ids générés, incohérences et messages sans texte."""

    def test_fil_nested_valide(self):
        commentaires = [
            {"id": "a", "text": "Bravo pour la décision"},
            {"id": "b", "text": "Non, contre", "parent_id": "a"},
            {"id": "c", "text": "Merci pour la précision", "parent_id": "b"},
        ]
        reponse = analyser_avec(FakePredictor(), commentaires)
        self.assertEqual(reponse["total"], 3)

    def test_parent_absent_leve_sans_texte(self):
        commentaires = [{"text": "TEXTE-PIEGE-à-masquer", "parent_id": "absent"}]
        with self.assertRaises(ThreadError) as ctx:
            analyser_avec(FakePredictor(), commentaires)
        self.assertNotIn("TEXTE-PIEGE", str(ctx.exception))

    def test_parent_cyclique_leve_sans_texte(self):
        commentaires = [
            {"id": "x", "text": "TEXTE-CYCLE-1", "parent_id": "y"},
            {"id": "y", "text": "TEXTE-CYCLE-2", "parent_id": "x"},
        ]
        with self.assertRaises(ThreadError) as ctx:
            analyser_avec(FakePredictor(), commentaires)
        self.assertNotIn("TEXTE-CYCLE", str(ctx.exception))

    def test_auto_parent_refuse(self):
        with self.assertRaises(ValueError):
            analyser_avec(FakePredictor(), [{"id": "z", "text": "bravo", "parent_id": "z"}])

    def test_mauvaise_chaine_levee(self):
        with self.assertRaises(ValueError):
            analyser_avec(FakePredictor(), [{"text": 12}])

    def test_titre_attendu_chaine(self):
        with self.assertRaises(ValueError):
            analyze(FakePredictor(), 3, DIX_COMMENTAIRES)

    def test_ids_generes_sautent_ceux_fournis(self):
        predicteur = Espion(version="v1")
        commentaires = [
            {"id": "c2", "text": "Bravo pour la décision"},
            {"text": "Non, contre"},        # → c1
            {"text": "Merci"},              # → c3 (c2 déjà fourni)
            {"id": "c5", "text": "Excellent"},
        ]
        analyser_avec(predicteur, commentaires)
        self.assertEqual(
            [e.comment_id for e in predicteur.reçues],
            ["c2", "c1", "c3", "c5"],
        )

    def test_post_id_enveloppe(self):
        predicteur = Espion()
        analyser_avec(predicteur, DIX_COMMENTAIRES)
        self.assertTrue(all(e.comment_id for e in predicteur.reçues))
        self.assertEqual(POST_ID_RECEPTION, "api:analyse")

    def test_texte_article_passe_au_post(self):
        # Le texte de l'article ne cascade nul part : analyse fonctionnelle.
        reponse = analyze(FakePredictor(), "Titre", DIX_COMMENTAIRES, text="Texte d'essai inventé")
        self.assertEqual(reponse["total"], 10)


if __name__ == "__main__":
    unittest.main()
