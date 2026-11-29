"""Tests de l'API HTTP (``fastapi.testclient`` + ``FakePredictor``).

- en-tête ``X-API-Key`` : absente ou fausse → 401 ; ``/v1/health`` sans clé ;
- contrat de réponse exact de ``POST /v1/analyze`` et absence de tout champ
  par commentaire (aucun texte renvoyé) ;
- limites : > 2 000 commentaires → 413, commentaire > 5 000 caractères → 413,
  titre > 500 caractères → 422 ;
- refus de démarrer si ``API_KEY`` est absente, vide ou factice ;
- journaux sans aucun texte de commentaire.
"""
import logging
import os
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from fasopulse_inference import FakePredictor
from fasopulse_inference.api import create_app
from fasopulse_inference.api import (
    MAX_CAR_COMMENTAIRE,
    MAX_COMMENTAIRES,
    VALEUR_EXEMPLE_CLE,
)
from fasopulse_inference.predictor import Prediction

CLE_TEST = "cle-de-test-inventee-0123456789"
ENTETE = {"X-API-Key": CLE_TEST}


def construire_client() -> TestClient:
    return TestClient(create_app(FakePredictor(), api_key=CLE_TEST))


CORPS_DIX = {
    "title": "Titre d'article inventé",
    "comments": [
        {"text": "Bravo, entièrement d'accord avec la décision annoncée"},
        {"text": "Non, je suis contre cette mesure"},
        {"text": "Mesures absurdes, je refuse ce projet"},
        {"text": "Quel est le calendrier des travaux annoncés ?"},
        {"text": "Merci pour la précision sur ce point"},
        {"text": "Vente de forfaits, promo sur les services"},
        {"text": "Je soutiens entièrement la décision"},
        {"text": "Publicité : abonnements à prix réduit"},
        {"text": "Excellent travail de l'équipe technique"},
        {"text": "Je note l'information diffusée"},
    ],
}
REPONSE_DIX = {
    "total": 10,
    "counts": {"favorable": 3, "defavorable": 2, "neutre": 3, "hors_sujet": 2},
    # PCC : moyenne des probabilités (0,7 / 0,1) → 2,8 / 2,2 / 2,8 / 2,2 sur 10.
    "percentages": {"favorable": 28.0, "defavorable": 22.0, "neutre": 28.0, "hors_sujet": 22.0},
    "percentages_on_topic": {"favorable": 35.9, "defavorable": 28.2, "neutre": 35.9},
    "ironie_rate": None,
    "toxique_rate": None,
    "confidence": {"mean_max_prob": 0.7, "low_confidence_share": 0.0},
    "model": {"run_id": "fake", "version": "v1"},
    "warnings": [],
}


class AuthentificationTests(unittest.TestCase):
    """401 : clé absente ou fausse ; /v1/health sans clé."""

    @classmethod
    def setUpClass(cls):
        cls.client = construire_client()

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_health_sans_cle(self):
        reponse = self.client.get("/v1/health")
        self.assertEqual(reponse.status_code, 200)
        self.assertEqual(reponse.json(), {"status": "ok"})

    def test_model_sans_cle(self):
        reponse = self.client.get("/v1/model")
        self.assertEqual(reponse.status_code, 401)

    def test_model_cle_fausse(self):
        reponse = self.client.get("/v1/model", headers={"X-API-Key": "fausse-0000"})
        self.assertEqual(reponse.status_code, 401)

    def test_model_cle_bonne(self):
        reponse = self.client.get("/v1/model", headers=ENTETE)
        self.assertEqual(reponse.status_code, 200)
        self.assertEqual(
            reponse.json(),
            {
                "run_id": "fake",
                "version": "v1",
                "labels": ["favorable", "defavorable", "neutre", "hors_sujet"],
            },
        )

    def test_analyze_sans_cle(self):
        reponse = self.client.post("/v1/analyze", json=CORPS_DIX)
        self.assertEqual(reponse.status_code, 401)

    def test_analyze_cle_fausse(self):
        reponse = self.client.post("/v1/analyze", headers={"X-API-Key": ""}, json=CORPS_DIX)
        self.assertEqual(reponse.status_code, 401)


class ContratApiTests(unittest.TestCase):
    """Réponse exacte de /v1/analyze et confidentialité de la sortie."""

    @classmethod
    def setUpClass(cls):
        cls.client = construire_client()

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_analyze_reponse_exacte(self):
        reponse = self.client.post("/v1/analyze", headers=ENTETE, json=CORPS_DIX)
        self.assertEqual(reponse.status_code, 200)
        self.assertEqual(reponse.json(), REPONSE_DIX)

    def test_ordre_des_cles_contraire_au_contrat(self):
        reponse = self.client.post("/v1/analyze", headers=ENTETE, json=CORPS_DIX)
        self.assertEqual(
            list(reponse.json()),
            ["total", "counts", "percentages", "percentages_on_topic",
             "ironie_rate", "toxique_rate", "confidence", "model", "warnings"],
        )

    def test_aucun_champ_par_commentaire(self):
        corps = {
            "title": "Titre d'article inventé",
            "text": "Texte d'essai inventé",
            "comments": [{"text": "Bravo pour ce travail", "id": "x1"}],
        }
        reponse = self.client.post("/v1/analyze", headers=ENTETE, json=corps)
        self.assertEqual(reponse.status_code, 200)
        brut = reponse.text
        # ni le texte du commentaire, ni son id, ni le titre de l'article
        self.assertNotIn("Bravo pour ce travail", brut)
        self.assertNotIn("x1", brut)
        self.assertNotIn("Texte d'essai inventé", brut)
        self.assertNotIn("Titre d'article inventé", brut)
        # aucun champ de prédiction unitaire ne fuit dans la réponse
        donnees = reponse.json()
        self.assertFalse(any(cle in donnees for cle in ("comments", "predictions", "text")))

    def test_corps_invalide_422(self):
        reponse = self.client.post("/v1/analyze", headers=ENTETE, json={"title": "sans commentaires"})
        self.assertEqual(reponse.status_code, 422)

    def test_fil_incoherent_422_sans_texte(self):
        corps = {"title": "titre", "comments": [{"text": "TEXTE-PIEGE-à-masquer", "parent_id": "absent"}]}
        reponse = self.client.post("/v1/analyze", headers=ENTETE, json=corps)
        self.assertEqual(reponse.status_code, 422)
        self.assertNotIn("TEXTE-PIEGE", reponse.text)

    def test_aucun_commentaire_exploitable_422(self):
        reponse = self.client.post(
            "/v1/analyze", headers=ENTETE, json={"title": "titre", "comments": []}
        )
        self.assertEqual(reponse.status_code, 422)
        self.assertIn("commentaire", reponse.json()["detail"])

    def test_ids_en_double_422_sans_texte(self):
        # Le fil exige des identifiants uniques : deux commentaires avec le
        # même ``id`` fourni → 422 (detail : « comment_id en double »), sans
        # aucun texte de commentaire dans la réponse.
        corps = {
            "title": "titre",
            "comments": [
                {"id": "doublon", "text": "TEXTE-DOUBLON-à-masquer"},
                {"id": "doublon", "text": "AUTRE-TEXTE-à-masquer"},
            ],
        }
        reponse = self.client.post("/v1/analyze", headers=ENTETE, json=corps)
        self.assertEqual(reponse.status_code, 422)
        self.assertIn("comment_id en double", reponse.json()["detail"])
        self.assertNotIn("TEXTE-DOUBLON", reponse.text)
        self.assertNotIn("AUTRE-TEXTE", reponse.text)

    def test_tous_les_commentaires_vides_422(self):
        # Aucun commentaire exploitable (tous vides) via l'API : 422, message
        # de haut niveau sans aucun texte reçu.
        corps = {"title": "titre", "comments": [{"text": "   "}, {"text": ""}, {"text": "\t\n"}]}
        reponse = self.client.post("/v1/analyze", headers=ENTETE, json=corps)
        self.assertEqual(reponse.status_code, 422)
        self.assertIn("aucun commentaire exploitable", reponse.json()["detail"])
        self.assertNotIn("100", reponse.text)  # aucun chiffre inventé


class PredicteurIncoherent:
    """Prédicteur factice incohérent : position « sur le sujet », probabilités hors_sujet.

    Aucun modèle, aucun texte consulté. Sert à figer le cas « position sur le
    sujet annoncée, mais aucune masse PCC sur le sujet » (aucun pourcentage
    ne doit être inventé).
    """

    run_id = "essai-incoherent"
    version = "v1"

    def predict(self, inputs):
        probas = {"favorable": 0.0, "defavorable": 0.0, "neutre": 0.0, "hors_sujet": 1.0}
        return [Prediction(position="favorable", probs=dict(probas)) for _ in inputs]


class PredicteurIncoherentTests(unittest.TestCase):
    """Prédicteur incohérent : 422, détail générique, aucun texte reçu."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app(PredicteurIncoherent(), api_key=CLE_TEST))

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_422_detail_generique_sans_texte(self):
        reponse = self.client.post(
            "/v1/analyze",
            headers=ENTETE,
            json={
                "title": "TITRE-PIEGE",
                "comments": [{"text": "TEXTE-PIEGE-à-masquer"}],
            },
        )
        self.assertEqual(reponse.status_code, 422)
        detail = reponse.json()["detail"]
        self.assertIn("prédicteur incohérent", detail)
        # le défaut vient de la prédiction, pas de la requête
        self.assertNotIn("requête rejetée", detail)
        # aucun texte reçu, ni titre ni commentaire
        self.assertNotIn("TEXTE-PIEGE", reponse.text)
        self.assertNotIn("TITRE-PIEGE", reponse.text)


class LimitesApiTests(unittest.TestCase):
    """413/422 aux limites 2000 commentaires / 5000 caractères / titre 500."""

    @classmethod
    def setUpClass(cls):
        cls.client = construire_client()

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_trop_de_commentaires_413(self):
        corps = {"title": "titre", "comments": [{"text": "Merci"} for _ in range(MAX_COMMENTAIRES + 1)]}
        reponse = self.client.post("/v1/analyze", headers=ENTETE, json=corps)
        self.assertEqual(reponse.status_code, 413)
        self.assertIn("trop de commentaires", reponse.json()["detail"])

    def test_2000_commentaires_acceptes(self):
        corps = {"title": "titre", "comments": [{"text": "Merci"} for _ in range(MAX_COMMENTAIRES)]}
        reponse = self.client.post("/v1/analyze", headers=ENTETE, json=corps)
        self.assertEqual(reponse.status_code, 200)
        self.assertEqual(reponse.json()["total"], MAX_COMMENTAIRES)

    def test_commentaire_trop_long_413(self):
        corps = {
            "title": "titre",
            "comments": [{"text": "a" * (MAX_CAR_COMMENTAIRE + 1)}],
        }
        reponse = self.client.post("/v1/analyze", headers=ENTETE, json=corps)
        self.assertEqual(reponse.status_code, 413)

    def test_commentaire_a_la_limite_accepte(self):
        corps = {"title": "titre", "comments": [{"text": "a" * MAX_CAR_COMMENTAIRE}]}
        reponse = self.client.post("/v1/analyze", headers=ENTETE, json=corps)
        self.assertEqual(reponse.status_code, 200)

    def test_titre_trop_long_422(self):
        corps = {"title": "t" * 501, "comments": [{"text": "Merci"}]}
        reponse = self.client.post("/v1/analyze", headers=ENTETE, json=corps)
        self.assertEqual(reponse.status_code, 422)

    def test_titre_a_la_limite_accepte(self):
        corps = {"title": "t" * 500, "comments": [{"text": "Merci"}]}
        reponse = self.client.post("/v1/analyze", headers=ENTETE, json=corps)
        self.assertEqual(reponse.status_code, 200)


class CleAuDemarrageTests(unittest.TestCase):
    """Refus explicite de démarrer : clé absente, vide ou factice (.env.example)."""

    def verifier_refus(self) -> None:
        from fasopulse_inference.api import _lire_cle_environnement

        with self.assertRaises(RuntimeError) as ctx:
            _lire_cle_environnement()
        # la valeur lue n'est jamais reprise dans le message
        message = str(ctx.exception)
        self.assertNotIn(VALEUR_EXEMPLE_CLE, message.replace("valeur factice", ""))

    def test_cle_absente_refus(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("API_KEY", None)
            self.verifier_refus()

    def test_cle_vide_refus(self):
        with mock.patch.dict(os.environ, {"API_KEY": ""}):  # noqa: F841
            self.verifier_refus()

    def test_cle_valeur_dexemple_refus(self):
        with mock.patch.dict(os.environ, {"API_KEY": VALEUR_EXEMPLE_CLE}):
            self.verifier_refus()

    def test_cle_valide_demarrage(self):
        from fastapi import FastAPI  # noqa: F401 — vérification d'import paresseux

        with mock.patch.dict(os.environ, {"API_KEY": CLE_TEST}):
            from fasopulse_inference.api import _lire_cle_environnement

            self.assertEqual(_lire_cle_environnement(), CLE_TEST)
            application = create_app(FakePredictor(), api_key=None)
            self.assertIsInstance(application, FastAPI)

    def test_compare_digest_utilise(self):
        # garde-fou de sécurité : la comparaison passe par hmac.compare_digest
        import inspect

        from fasopulse_inference import api

        source = inspect.getsource(api)
        self.assertIn("compare_digest", source)


class JournauxTests(unittest.TestCase):
    """Aucun texte de commentaire n'atterrit dans les journaux."""

    def test_aucun_texte_recu_dans_les_journaux(self):
        enregistrements = []

        class Capteur(logging.Handler):
            def emit(self, record):
                enregistrements.append(record.getMessage())

        capteur = Capteur(level=logging.DEBUG)
        racine = logging.getLogger()
        racine.addHandler(capteur)
        racine.setLevel(logging.DEBUG)
        try:
            client = construire_client()
            reponse = client.post(
                "/v1/analyze",
                headers=ENTETE,
                json={
                    "title": "TITRE-FILTRE-SECRETS-Test",
                    "comments": [
                        {"text": "COMMISSAIRE-PIEGE-CECI-NE-DOIT-PAS-APPARAITRE", "id": "id-piege"},
                        {"text": "Merci"},
                    ],
                },
            )
            self.assertEqual(reponse.status_code, 200)
            client.close()
        finally:
            racine.removeHandler(capteur)
        joint = "\n".join(enregistrements)
        self.assertNotIn("COMMISSAIRE-PIEGE", joint)
        self.assertNotIn("TITRE-FILTRE", joint)
        self.assertNotIn("id-piege", joint)


if __name__ == "__main__":
    unittest.main()
