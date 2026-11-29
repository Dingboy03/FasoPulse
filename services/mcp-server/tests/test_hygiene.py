"""Hygiène du paquet : aucune URL en dur, aucune clé en dur, aucun journal.

Balayage du code source (``src/fasopulse_mcp``) :

- aucun schéma ``http://`` / ``https://`` : l'adresse vient toujours de
  l'environnement (le décor couvre 127.0.0.1, un réseau local, un
  tunnel… sans toucher au code) ;
- la valeur factice « changez-moi » est admise **uniquement** dans
  ``cli.py`` (consigne de refus, comme pour l'API d'inférence) et
  nulle part ailleurs ;
- aucune chaîne qui ressemble à une clé (héxadécimale longue) ;
- aucun appel au module ``logging`` côté code applicatif.

La clé de test (``CLE_TEST``) vit dans les tests, jamais dans le code.
"""
import re
import unittest
from pathlib import Path

from . import CLE_TEST, URL_INF

_SRC = Path(__file__).resolve().parents[1] / "src" / "fasopulse_mcp"
SOURCES = sorted(p.name for p in _SRC.glob("*.py"))
SANS_CONSIGNE = ("client.py", "server.py", "__init__.py", "__main__.py")  # cli.py : consigne admise
SCHÉMA_URL = re.compile(r"https?://", re.IGNORECASE)
HÉXADÉCIMALE_LONGUE = re.compile(r"\b[0-9a-f]{32,}\b")


class BalayageDesSourcesTests(unittest.TestCase):
    """Le code applicatif ne contient ni URL ni clé, et ne log pas."""

    def test_les_sources_attendues_sont_balayées(self):
        # Garde-fou : si un fichier disparaît ou est renommé, ce test meurt.
        self.assertIn("client.py", SOURCES)
        self.assertIn("cli.py", SOURCES)
        self.assertIn("server.py", SOURCES)

    def test_aucun_schéma_HTTP_dans_le_code(self):
        for nom in SOURCES:
            texte = (_SRC / nom).read_text(encoding="utf-8")
            self.assertIsNone(
                SCHÉMA_URL.search(texte),
                f"{nom} contient un schéma d'URL en dur (l'adresse vient de l'environnement)",
            )

    def test_aucune_url_de_test_dans_le_code(self):
        for nom in SOURCES:
            self.assertNotIn(URL_INF, (_SRC / nom).read_text(encoding="utf-8"))

    def test_clé_factice_uniquement_dans_cli(self):
        for nom in SOURCES:
            texte = (_SRC / nom).read_text(encoding="utf-8")
            if nom in SANS_CONSIGNE:
                self.assertNotIn("changez-moi", texte)
            else:
                self.assertIn("changez-moi", texte,
                              "cli.py porte la consigne de refus de la valeur factice")

    def test_aucune_clé_testée_ni_fuite_de_héxadécimale(self):
        for nom in SOURCES:
            texte = (_SRC / nom).read_text(encoding="utf-8")
            self.assertNotIn(CLE_TEST, texte)
            self.assertIsNone(HÉXADÉCIMALE_LONGUE.search(texte))

    def test_aucun_journal_dans_le_code_applicatif(self):
        # Une évidence redondante avec ``test_client`` : ici, source à source.
        for nom in SOURCES:
            texte = (_SRC / nom).read_text(encoding="utf-8")
            self.assertNotRegex(texte, r"\blogging\b",
                                f"{nom} : le paquet n'écrit aucun journal")

    def test_la_clé_ne_voyage_que_dans_le_nom_d_en_tête(self):
        # Le nom d'en-tête est un contrat public ; les valeurs ne le sont pas.
        texte = (_SRC / "client.py").read_text(encoding="utf-8")
        self.assertIn('X-API-Key', texte)
        self.assertNotRegex(texte, r"api_key\s*=\s*['\"]")  # aucune affectation à une constante clé


if __name__ == "__main__":
    unittest.main()
