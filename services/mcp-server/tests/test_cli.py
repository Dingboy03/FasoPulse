"""Tests de la ligne de commande (Étape 3) : environnement et refus de démarrage.

Deux niveaux :

1. ``lire_environnement`` en direct (rapide) : variables exigées, clé
   factice refusée, délai analysé — la clé n'apparaît jamais dans un
   message ;
2. ``python -m fasopulse_mcp`` en **sous-processus** pour les refus :
   code 2, message sur stderr, et surtout **pas de serveur démarré** —
   si le serveur démarrait, il resterait bloqué sur stdin et le test
   dépasserait son délai (échec).
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

from fasopulse_mcp.cli import lire_environnement

from . import CLE_TEST, URL_INF

_RACINE = Path(__file__).resolve().parents[3]
_SRC = _RACINE / "services" / "mcp-server" / "src"


class EnvironnementTests(unittest.TestCase):
    """Validation des trois variables, message sans la clé lue."""

    def vérifier_refus(self, environ: dict[str, str]) -> str:
        with self.assertRaises(RuntimeError) as vu:
            lire_environnement(environ)
        message = str(vu.exception)
        self.assertNotIn(CLE_TEST, message, "le message ne reprend jamais la clé")
        return message

    def test_url_absente_ou_vide_refusée(self):
        message = self.vérifier_refus({"API_KEY": CLE_TEST})
        self.assertIn("FASOPULSE_API_URL", message)
        self.vérifier_refus({"FASOPULSE_API_URL": "   ", "API_KEY": CLE_TEST})

    def test_clé_absente_ou_vide_refusée(self):
        cas = ({"FASOPULSE_API_URL": URL_INF},
               {"FASOPULSE_API_URL": URL_INF, "API_KEY": ""},
               {"FASOPULSE_API_URL": URL_INF, "API_KEY": "  "})
        for environ in cas:
            message = self.vérifier_refus(environ)
            self.assertIn("API_KEY", message)

    def test_clé_factice_refusée(self):
        for factice in ("changez-moi", "  changez-moi  "):
            message = self.vérifier_refus(
                {"FASOPULSE_API_URL": URL_INF, "API_KEY": factice}
            )
            self.assertIn("refuse de démarrer", message)
            self.assertIn(".env.example", message)
        # Une clé qui ne fait que commencer par la valeur factice reste distincte :
        lecture = lire_environnement(
            {"FASOPULSE_API_URL": URL_INF, "API_KEY": "changez-moi-cle-forte-9"}
        )
        self.assertEqual(lecture[1], "changez-moi-cle-forte-9")

    def test_délai_par_défaut_et_lecture_valide(self):
        lignes = lire_environnement({"FASOPULSE_API_URL": URL_INF, "API_KEY": CLE_TEST})
        self.assertEqual(lignes, (URL_INF, CLE_TEST, 60.0))
        explicite = lire_environnement(
            {"FASOPULSE_API_URL": URL_INF, "API_KEY": CLE_TEST, "FASOPULSE_API_TIMEOUT": "30"}
        )
        self.assertEqual(explicite, (URL_INF, CLE_TEST, 30.0))

    def test_délai_invalide_refusé(self):
        for facteur in ("abc", "1,5", "0", "-2"):
            message = self.vérifier_refus(
                {"FASOPULSE_API_URL": URL_INF, "API_KEY": CLE_TEST,
                 "FASOPULSE_API_TIMEOUT": facteur}
            )
            self.assertIn("FASOPULSE_API_TIMEOUT", message)

    def test_adresses_et_clés_épurées(self):
        lignes = lire_environnement(
            {"FASOPULSE_API_URL": "  " + URL_INF + "/  ", "API_KEY": "  " + CLE_TEST}
        )
        self.assertEqual(lignes[0], URL_INF + "/")  # espaces retirés ; le client coupe le « / » final
        self.assertEqual(lignes[1], CLE_TEST)


class RefusSousProcessusTests(unittest.TestCase):
    """``python -m fasopulse_mcp`` refuse de démarrer : code 2, en un éclair.

    Env minimale (PATH propre) : si le serveur démarrerait, il
    attendrait sur stdin et le test dépasserait ``timeout`` — échec
    net, soit la preuve du refus.
    """
    TEMPS_LIMITE = 120

    @classmethod
    def lancer(cls, environ: dict[str, str]) -> subprocess.CompletedProcess:
        base = {
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "PYTHONPATH": str(_SRC),
        }
        return subprocess.run(
            [sys.executable, "-m", "fasopulse_mcp"],
            env={**base, **environ},
            capture_output=True, text=True, timeout=cls.TEMPS_LIMITE,
            input="", cwd=str(_RACINE), check=False,
        )

    def test_clé_absente(self):
        fini = self.lancer({"FASOPULSE_API_URL": URL_INF})
        self.assertEqual(fini.returncode, 2, fini.stderr)
        self.assertIn("API_KEY", fini.stderr)
        self.assertIn("refuse de démarrer", fini.stderr)

    def test_clé_vide(self):
        fini = self.lancer({"FASOPULSE_API_URL": URL_INF, "API_KEY": "  "})
        self.assertEqual(fini.returncode, 2, fini.stderr)
        self.assertIn("API_KEY", fini.stderr)

    def test_clé_factice(self):
        fini = self.lancer({"FASOPULSE_API_URL": URL_INF, "API_KEY": "changez-moi"})
        self.assertEqual(fini.returncode, 2, fini.stderr)
        # La consigne cite « .env.example » : la valeur factice elle-même
        # (et une clé lue, jamais) ne revient pas en clair.
        self.assertIn(".env.example", fini.stderr)
        self.assertNotIn("changez-moi", fini.stderr)

    def test_url_absente(self):
        fini = self.lancer({"API_KEY": CLE_TEST})
        self.assertEqual(fini.returncode, 2, fini.stderr)
        self.assertIn("FASOPULSE_API_URL", fini.stderr)

    def test_délai_invalide(self):
        fini = self.lancer({"FASOPULSE_API_URL": URL_INF, "API_KEY": CLE_TEST,
                            "FASOPULSE_API_TIMEOUT": "demain"})
        self.assertEqual(fini.returncode, 2, fini.stderr)
        self.assertIn("FASOPULSE_API_TIMEOUT", fini.stderr)

    def test_aucune_sortie_sur_stdout_pour_les_refus(self):
        # stdout est réservé au protocole MCP : jamais de message du CLI dessus.
        fini = self.lancer({"API_KEY": CLE_TEST})
        self.assertEqual(fini.stdout, "", fini.stdout)


class ClientConstruitDepuisEnvironnementTests(unittest.TestCase):
    """``construire_client`` : le client porte bien les valeurs lues."""

    def test_le_client_utilise_l_url_lue_et_le_délai_lu(self):
        import httpx

        from fasopulse_mcp.cli import construire_client

        capture: dict = {}

        def aide(requête: httpx.Request) -> httpx.Response:
            capture["url"] = str(requête.url)
            return httpx.Response(200, json={"status": "ok"})

        délégué = construire_client(
            {"FASOPULSE_API_URL": URL_INF + "/", "API_KEY": CLE_TEST,
             "FASOPULSE_API_TIMEOUT": "7"}
        )
        délégué._transport = httpx.MockTransport(aide)
        self.assertEqual(délégué.health(), {"status": "ok"})
        self.assertEqual(capture["url"], URL_INF + "/v1/health")
        self.assertEqual(délégué._timeout, 7.0)  # délai lu, pas le défaut


if __name__ == "__main__":
    unittest.main()
