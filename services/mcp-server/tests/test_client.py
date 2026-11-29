"""Tests du client HTTP (Étape 1) — transport simulé, réseau réel jamais touché.

Chaque appel passe par ``httpx.MockTransport`` : on vérifie méthode,
URL, corps JSON, en-tête ``X-API-Key`` (présent sur model et analyze,
absent de health), la restitution telle quelle de la réponse, puis la
traduction des erreurs HTTP et des dépassements de délai. Les messages
d'erreur ne doivent pas contenir la clé ni le texte des commentaires,
et rien ne doit sortir dans les journaux.
"""
import inspect
import json
import logging
import unittest

import httpx

from fasopulse_mcp.client import (
    AuthError,
    InvalidRequestError,
    InvalidResponseError,
    InferenceClient,
    PayloadTooLargeError,
    ServerError,
    TimeoutError,
    UnreachableError,
)

from . import CLE_TEST, COMMENTAIRES, REPONSE, TEXTE_ARTICLE, TITRE, URL_INF


class ClientSimuléTests(unittest.TestCase):
    """Base : le faux serveur capture la requête vue (méthode, URL, corps)."""

    @classmethod
    def client_simulé(cls, réponse: httpx.Response | Exception) -> tuple[InferenceClient, dict]:
        """Construit un client branché sur un serveur HTTP simulé.

        La capture enregistre la méthode, l'URL finale, les en-têtes et le
        corps JSON de la requête vue par le faux serveur.
        """
        capture: dict = {}

        def aide_de_simul(requête: httpx.Request) -> httpx.Response:
            if isinstance(réponse, Exception):
                raise réponse
            capture["méthode"] = requête.method
            capture["url"] = str(requête.url)
            capture["en_têtes"] = {k.lower(): v for k, v in requête.headers.items()}
            capture["clé_dans_url"] = CLE_TEST in str(requête.url)
            capture["corps"] = requête.read().decode("utf-8")
            return réponse

        return (
            InferenceClient(URL_INF, CLE_TEST, transport=httpx.MockTransport(aide_de_simul)),
            capture,
        )


class HealthSansCléTests(ClientSimuléTests):
    """``health()`` : GET correct et **sans** en-tête de clé (contrat § 5)."""

    def test_appel_correct_et_réponse_telle_quelle(self):
        charge = {"status": "ok"}
        client, capture = self.client_simulé(httpx.Response(200, json=charge))
        self.assertEqual(client.health(), charge)  # restitution telle quelle
        self.assertEqual(capture["méthode"], "GET")
        self.assertEqual(capture["url"], URL_INF + "/v1/health")
        self.assertNotIn("x-api-key", capture["en_têtes"])


class ModelAvecCléTests(ClientSimuléTests):
    """``model()`` : GET avec l'en-tête ``X-API-Key`` exact, réponse telle quelle."""

    def test_appel_correct(self):
        charge = {"run_id": "run-essai", "version": "v1", "labels": ["favorable", "defavorable"]}
        client, capture = self.client_simulé(httpx.Response(200, json=charge))
        self.assertEqual(client.model(), charge)
        self.assertEqual(capture["méthode"], "GET")
        self.assertEqual(capture["url"], URL_INF + "/v1/model")
        self.assertEqual(capture["en_têtes"].get("x-api-key"), CLE_TEST)


class AnalyzeAppelTests(ClientSimuléTests):
    """``analyze()`` : POST, corps JSON conforme, en-tête de clé, URL propre."""

    def vérifier_enveloppe(self, capture: dict) -> None:
        """La requête POST doit être correcte et ne rien dévoiler par son URL."""
        self.assertEqual(capture["méthode"], "POST")
        self.assertEqual(capture["url"], URL_INF + "/v1/analyze")
        self.assertFalse(capture["clé_dans_url"], "la clé ne voyage jamais dans l'URL")
        self.assertNotIn(CLE_TEST, capture["corps"], "ni dans le corps")
        self.assertEqual(capture["en_têtes"].get("x-api-key"), CLE_TEST)

    def test_liste_de_textes_devenue_dictionnaires(self):
        client, capture = self.client_simulé(httpx.Response(200, json=REPONSE))
        reçu = client.analyze(TITRE, COMMENTAIRES, text=TEXTE_ARTICLE)
        self.assertEqual(reçu, REPONSE)
        corps = json.loads(capture["corps"])
        self.assertEqual(
            corps,
            {
                "title": TITRE,
                "text": TEXTE_ARTICLE,
                "comments": [{"text": c} for c in COMMENTAIRES],
            },
        )

    def test_texte_absent_et_commentaire_dict_transmis_avec_parent(self):
        client, capture = self.client_simulé(httpx.Response(200, json=REPONSE))
        commentaire = {"text": COMMENTAIRES[0], "parent_id": None}
        client.analyze(TITRE, [commentaire])  # ``text`` omis
        corps = json.loads(capture["corps"])
        self.assertIsNone(corps["text"])
        self.assertEqual(corps["comments"], [commentaire])

    def test_url_ne_contient_rien_du_contenu(self):
        client, capture = self.client_simulé(httpx.Response(200, json=REPONSE))
        client.analyze(TITRE, COMMENTAIRES)
        for morceau_interdit in (TITRE, *COMMENTAIRES, TEXTE_ARTICLE):
            self.assertNotIn(morceau_interdit, capture["url"])


class ErreursHTTPTests(unittest.TestCase):
    """Codes du contrat §5 traduits en erreurs claires, sans fuite de contenu."""

    def vérifier(
        self,
        statut: int,
        classe: type[Exception],
        appel: str,
    ) -> str:
        """Facture : le message cite le statut et sa cause, jamais le contenu."""
        def aide(requête: httpx.Request) -> httpx.Response:
            return httpx.Response(statut, json={"detail": "détail-côté-serveur"})

        client = InferenceClient(URL_INF, CLE_TEST, transport=httpx.MockTransport(aide))
        if appel in ("health", "model"):
            with self.assertRaises(classe) as vu:
                getattr(client, appel)()
        else:
            with self.assertRaises(classe) as vu:
                client.analyze(TITRE, COMMENTAIRES)
        message = str(vu.exception)
        self.assertIn(str(statut), message)
        self.assertNotIn(CLE_TEST, message)
        self.assertNotIn(TITRE, message)
        for texte in COMMENTAIRES:
            self.assertNotIn(texte, message)
        self.assertNotIn("détail-côté-serveur", message)  # le corps n'est jamais repris
        return message

    def test_401_est_auth_error(self):
        message = self.vérifier(401, AuthError, "analyze")
        self.assertIn("clé d'API", message)

    def test_403_est_aussi_auth_error(self):
        self.vérifier(403, AuthError, "model")

    def test_413_est_charge_trop_grande(self):
        message = self.vérifier(413, PayloadTooLargeError, "analyze")
        self.assertIn("commentaires", message)

    def test_422_est_requête_refusée(self):
        message = self.vérifier(422, InvalidRequestError, "analyze")
        self.assertIn("requête rejetée", message)

    def test_404_est_requête_rejetée(self):
        message = self.vérifier(404, InvalidRequestError, "model")
        self.assertIn("réponse inattendue", message)

    def test_500_est_erreur_serveur(self):
        self.vérifier(500, ServerError, "health")

    def test_503_est_erreur_serveur(self):
        message = self.vérifier(503, ServerError, "health")
        self.assertIn("503", message)  # la présence du statut suffit, rien d'autre ne la vaut


class DépassementEtRéseauTests(unittest.TestCase):
    """Timeouts et API injoignable : messages clairs, sans contenu ni clé."""

    def test_délai_dépassé_cite_le_délai_prévu(self):
        def aide(requête: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("réseau trop lent")

        client = InferenceClient(URL_INF, CLE_TEST, timeout=5,
                                 transport=httpx.MockTransport(aide))
        with self.assertRaises(TimeoutError) as vu:
            client.analyze(TITRE, COMMENTAIRES)
        message = str(vu.exception)
        self.assertIn("délai dépassé", message)
        self.assertIn("5 s", message)
        self.assertNotIn(CLE_TEST, message)
        for texte in COMMENTAIRES:
            self.assertNotIn(texte, message)

    def test_api_injoignable(self):
        def aide(requête: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connexion refusée")

        client = InferenceClient(URL_INF, CLE_TEST, transport=httpx.MockTransport(aide))
        with self.assertRaises(UnreachableError) as vu:
            client.health()
        self.assertIn("injoignable", str(vu.exception))
        self.assertNotIn(CLE_TEST, str(vu.exception))


class RéponseIllisibleTests(unittest.TestCase):
    """Corps 2xx non JSON : erreur claire, sans reprendre le corps."""

    def test_corps_non_json_et_corps_jamais_rappelé(self):
        marque = "corps-html-inattendu"
        client = InferenceClient(
            URL_INF, CLE_TEST,
            transport=httpx.MockTransport(
                lambda requête: httpx.Response(200, content=b"<html>" + marque.encode())
            ),
        )
        with self.assertRaises(InvalidResponseError) as vu:
            client.health()
        self.assertNotIn(marque, str(vu.exception))


class SignatureSansDéfautTests(unittest.TestCase):
    """Aucune URL, aucune clé, aucun délai caché : tout doit rester explicite."""

    def vérifier_paramètre(self, nom: str, obligatoire: bool, défaut: object | None = None) -> None:
        paramètre = inspect.signature(InferenceClient.__init__).parameters[nom]
        if obligatoire:
            self.assertIs(paramètre.default, inspect.Parameter.empty,
                          f"{nom} doit être obligatoire (aucune valeur par défaut en dur)")
        else:
            self.assertEqual(paramètre.default, défaut)

    def test_base_url_et_clé_mises_explicitement(self):
        self.vérifier_paramètre("base_url", True)
        self.vérifier_paramètre("api_key", True)

    def test_délai_par_défaut_60_secondes(self):
        self.vérifier_paramètre("timeout", False, 60.0)

    def test_valeurs_vides_ou_nulles_refusées(self):
        for cas in (("", CLE_TEST, 60.0),
                    (URL_INF, "", 60.0),
                    (URL_INF, CLE_TEST, 0.0),
                    (URL_INF, CLE_TEST, -3.0)):
            with self.assertRaises(ValueError):
                InferenceClient(*cas)

    def test_url_avec_slash_final_normalisée(self):
        capture: dict = {}

        def aide(requête: httpx.Request) -> httpx.Response:
            capture["url"] = str(requête.url)
            return httpx.Response(200, json={"status": "ok"})

        client = InferenceClient(URL_INF + "/", CLE_TEST, transport=httpx.MockTransport(aide))
        self.assertEqual(client.health(), {"status": "ok"})
        # Le « / » final de l'adresse ne doit pas produire d'URL dédoublée.
        self.assertEqual(capture["url"], URL_INF + "/v1/health")


class AucuneJournalisationTests(unittest.TestCase):
    """Rien ne sort dans les journaux : capture de tout ce que Python log.

    Un handler est accroché au logger racine (niveau DEBUG) pendant les
    trois appels et sur une erreur : aucun enregistrement ne doit
    contenir la clé, le titre ou le texte des commentaires.
    """

    class _Capture(logging.Handler):
        def __init__(self):
            super().__init__(level=logging.DEBUG)
            self.contenu: list[str] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.contenu.append(record.getMessage())

    def test_rien_ne_sort(self):
        capture = self._Capture()
        racine = logging.getLogger()
        racine.addHandler(capture)
        racine.setLevel(logging.DEBUG)
        try:
            client, _ = HealthSansCléTests.client_simulé(httpx.Response(200, json=REPONSE))
            client.health()
            client.model()
            client.analyze(TITRE, COMMENTAIRES)
            temps_erroné, _ = HealthSansCléTests.client_simulé(httpx.Response(401, json={}))
            with self.assertRaises(AuthError):
                temps_erroné.analyze(TITRE, COMMENTAIRES)
        finally:
            racine.removeHandler(capture)
            racine.setLevel(logging.WARNING)
        for ligne in capture.contenu:
            self.assertNotIn(CLE_TEST, ligne, "la clé ne doit pas sortir dans les journaux")
            self.assertNotIn(TITRE, ligne)
            for texte in COMMENTAIRES:
                self.assertNotIn(texte, ligne)
            self.assertNotIn(TEXTE_ARTICLE, ligne)


if __name__ == "__main__":
    unittest.main()
