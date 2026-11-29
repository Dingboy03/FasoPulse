"""Tests du serveur MCP (Étape 2) : formule du résumé et câblage FastMCP.

Le résumé est testé **comme une spécification** : chaque chiffre vient
de la réponse de l'API, aucun n'est inventé, et la phrase ne peut pas
contenir de texte de commentaire (la fonction ne voit que des
agrégats — le test le prouve en glissant des textes d'essai dans la
réponse, où ils n'ont rien à faire).

Les tests de câblage exigent le SDK ``mcp`` : sautés avec un motif
explicite s'il est absent (le reste de la suite suffit sans lui).
"""
import asyncio
import copy
import importlib.util
import unittest

import httpx

SDK_DISPONIBLE = importlib.util.find_spec("mcp") is not None
MOTIF_SANS_SDK = "SDK « mcp » non installé : câblage non testé (pip install -e services/mcp-server)"

from . import CLE_TEST, COMMENTAIRES, REPONSE, RESUME_ATTENDU, URL_INF


class FormuleDuRésuméTests(unittest.TestCase):
    """``resume()`` : une phrase, des agrégats, aucun chiffre inventé."""

    @classmethod
    def setUpClass(cls):
        from fasopulse_mcp.server import reponse_avec_resume, resume

        cls.resume = staticmethod(resume)
        cls.avec_resume = staticmethod(reponse_avec_resume)

    def test_réponse_complete_du_contrat(self):
        self.assertEqual(self.resume(REPONSE), RESUME_ATTENDU)

    def test_une_seule_phrase(self):
        sortie = self.resume(REPONSE)
        self.assertEqual(sortie.count("."), 1, "une seule phrase, terminée par un point")
        self.assertTrue(sortie.endswith("."))

    def test_total_absent_reconstruit_depuis_les_counts(self):
        # « total » est garanti par le contrat ; sinon, somme des counts (pas d'invention).
        sans_total = {k: v for k, v in REPONSE.items() if k != "total"}
        self.assertEqual(self.resume(sans_total), RESUME_ATTENDU)

    def test_total_et_counts_absents(self):
        sans_totals = {k: v for k, v in REPONSE.items() if k not in ("total", "counts")}
        sortie = self.resume(sans_totals)
        self.assertIn("Nombre de commentaires inconnu", sortie)
        self.assertIn("46 % défavorables", sortie)

    def test_ironie_et_toxicité_absents(self):
        sans_taux = {k: v for k, v in REPONSE.items() if k not in ("ironie_rate", "toxique_rate")}
        self.assertEqual(
            self.resume(sans_taux),
            "Sur 120 commentaires : 46 % défavorables, 33 % favorables, "
            "12 % neutres, 8 % hors-sujet.",
        )

    def test_réponse_vide_aucun_chiffre_inventé(self):
        sortie = self.resume({})
        self.assertNotRegex(sortie, r"\d", "aucun chiffre ne doit être fabriqué")
        self.assertIn("sans agrégat exploitable", sortie)

    def test_réponse_non_dict_aucun_chiffre_inventé(self):
        self.assertNotRegex(self.resume(None), r"\d")
        self.assertNotRegex(self.resume("texte"), r"\d")

    def test_textes_de_commentaires_glissés_dans_la_réponse_ignorés(self):
        # Champ hors contrat (greffé pour le test) : il ne doit pas remonter.
        empoisonnée = {**REPONSE, "comments": COMMENTAIRES}
        sortie = self.resume(empoisonnée)
        for texte in COMMENTAIRES:
            self.assertNotIn(texte, sortie)


class RéponseAvecRésuméTests(unittest.TestCase):
    """``reponse_avec_resume()`` : la réponse telle quelle, plus ``summary``."""

    @classmethod
    def setUpClass(cls):
        from fasopulse_mcp.server import reponse_avec_resume

        cls.avec_resume = staticmethod(reponse_avec_resume)

    def test_la_réponse_est_restituée_et_summary_ajouté(self):
        sortie = self.avec_resume(REPONSE)
        self.assertEqual({k: v for k, v in sortie.items() if k != "summary"}, REPONSE)
        self.assertEqual(sortie["summary"], RESUME_ATTENDU)

    def test_l_entrée_n_est_pas_modifiée(self):
        avant = copy.deepcopy(REPONSE)
        self.avec_resume(REPONSE)
        self.assertEqual(REPONSE, avant)

    def test_entrée_non_dict_refusée(self):
        with self.assertRaises(TypeError):
            self.avec_resume("agrégats")


@unittest.skipUnless(SDK_DISPONIBLE, MOTIF_SANS_SDK)
class CâblageFastMCPTests(unittest.TestCase):
    """Le serveur expose exactement trois outils, en français, sans collecte."""

    @classmethod
    def serveur_capteur(cls, réponse) -> tuple[object, dict]:
        """FastMCP branché sur un faux serveur HTTP qui capture la requête vue.

        La capture enregistre la méthode, l'URL finale et les en-têtes de
        la requête vue par le faux serveur (même motif que dans
        ``test_client.py``) : les tests peuvent ainsi affirmer **au
        niveau du serveur** ce que l'outil fait réellement partir.
        """
        capture: dict = {}

        def aide_de_simul(requête: httpx.Request) -> httpx.Response:
            capture["méthode"] = requête.method
            capture["url"] = str(requête.url)
            capture["en_têtes"] = {k.lower(): v for k, v in requête.headers.items()}
            return httpx.Response(200, json=réponse)

        from fasopulse_mcp.client import InferenceClient
        from fasopulse_mcp.server import create_server

        client = InferenceClient(
            URL_INF, CLE_TEST,
            transport=httpx.MockTransport(aide_de_simul),
        )
        return create_server(client), capture

    @classmethod
    def serveur_simulé(cls, réponse) -> object:
        """FastMCP branché sur un faux serveur HTTP (aucun réseau)."""
        return cls.serveur_capteur(réponse)[0]

    def test_exactement_trois_outils_en_français(self):
        serveur = self.serveur_simulé({"status": "ok"})
        outils = asyncio.run(serveur.list_tools())
        noms = {outil.name for outil in outils}
        self.assertEqual(noms, {"analyze_comments", "model_info", "health"})
        par_nom = {outil.name: outil for outil in outils}
        # Mention exigée dans toutes les descriptions (résultats agrégés uniquement).
        for nom in noms:
            self.assertIn("aucune analyse par commentaire ni par auteur", par_nom[nom].description)
        self.assertIn("pourcentages", par_nom["analyze_comments"].description.lower())

    def test_paramètres_d_analyze_comments(self):
        serveur = self.serveur_simulé({"status": "ok"})
        outils = {o.name: o for o in asyncio.run(serveur.list_tools())}
        schéma = outils["analyze_comments"].inputSchema
        self.assertEqual(set(schéma["properties"]), {"title", "comments", "article_text"})
        self.assertEqual(schéma["properties"]["comments"]["type"], "array")
        self.assertEqual(
            set(schéma.get("required", [])),
            {"title", "comments"},
            "article_text seul est optionnel (défaut None)",
        )

    def test_appel_de_health_renvoie_la_réponse(self):
        charge = {"status": "ok"}
        serveur, capture = self.serveur_capteur(charge)
        sortie = asyncio.run(serveur.call_tool("health", {}))
        self.assertIn("ok", str(sortie))
        # Au niveau du serveur : GET sur /v1/health et **sans** en-tête de
        # clé (contrat § 5), comme le fait le client seul.
        self.assertEqual(capture["méthode"], "GET")
        self.assertEqual(capture["url"], URL_INF + "/v1/health")
        self.assertNotIn("x-api-key", capture["en_têtes"])

    def test_appel_d_analyze_ajoute_un_résumé_agrégé(self):
        serveur = self.serveur_simulé(REPONSE)
        sortie = asyncio.run(serveur.call_tool(
            "analyze_comments",
            {"title": "Article d'essai", "comments": list(COMMENTAIRES)},
        ))
        texte = str(sortie)
        self.assertIn("summary", texte)
        self.assertIn("Sur 120 commentaires", texte)
        self.assertIn("46 % défavorables", texte)
        for commentaire in COMMENTAIRES:
            self.assertNotIn(commentaire, texte, "aucun texte de commentaire ne sort")

    def test_un_client_est_obligatoire(self):
        from fasopulse_mcp.server import create_server

        with self.assertRaises(TypeError):
            create_server(None)  # rien de « par défaut » : ni URL ni clé cachée


if __name__ == "__main__":
    unittest.main()
