"""Tests de la ligne de commande (aide, arguments) — sans démarrer de serveur.

``serve`` tourne en continu (uvicorn) : on teste ici l'analyse des arguments
et l'échec explicite de démarrage, pas l'écoute HTTP.
"""
import contextlib
import io
import unittest

from fasopulse_inference.cli import main


class AideCliTests(unittest.TestCase):
    """``serve --help`` : options visibles, FakePredictor documenté, sortie 0."""

    def verifier_aide(self, arguments: list[str]) -> tuple[int, str]:
        sortie = io.StringIO()
        try:
            with contextlib.redirect_stdout(sortie):
                main(arguments)
        except SystemExit as fin:
            return fin.code or 0, sortie.getvalue()
        return 0, sortie.getvalue()

    def test_aide_serve(self):
        code, texte = self.verifier_aide(["serve", "--help"])
        self.assertEqual(code, 0)
        self.assertIn("--model", texte)
        self.assertIn("--host", texte)
        self.assertIn("--port", texte)
        self.assertIn("fake", texte)
        self.assertIn("127.0.0.1", texte)

    def test_aide_programme(self):
        code, texte = self.verifier_aide(["--help"])
        self.assertEqual(code, 0)
        self.assertIn("serve", texte)

    def test_sous_commande_manquante_exit_2(self):
        sortie = io.StringIO()
        try:
            with contextlib.redirect_stderr(sortie):
                main([])
        except SystemExit as fin:
            self.assertEqual(fin.code, 2)
        else:
            self.fail("l'absence de sous-commande doit terminer en erreur")
        self.assertIn("commande", sortie.getvalue())


class DemarrageRefuseCliTests(unittest.TestCase):
    """Un démarrage impossible renvoie le code 2 avec un message explicite."""

    def verifier_code_2(self, arguments: list[str]) -> str:
        erreurs = io.StringIO()
        try:
            with contextlib.redirect_stderr(erreurs):
                code = main(arguments)
        except SystemExit as fin:
            code = fin.code
        self.assertEqual(code, 2)
        return erreurs.getvalue()

    def test_modele_dossier_inexistant(self):
        # dossier courant : « run.json » n'y est pas
        messages = self.verifier_code_2(["serve", "--model", "fake-nest-pas-un-mot-cle-attendu"])
        self.assertIn("erreur", messages)


if __name__ == "__main__":
    unittest.main()
