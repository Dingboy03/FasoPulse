import unittest

from fasopulse_anonymizer.pseudonym import is_pseudonym, pseudonymize

from . import SALT


class PseudonymTests(unittest.TestCase):
    def test_stable_and_normalized(self):
        a = pseudonymize("Jean  Fictif", SALT)
        self.assertEqual(a, pseudonymize("jean fictif", SALT))
        self.assertEqual(a, pseudonymize(" JEAN\tFICTIF ", SALT))
        self.assertRegex(a, r"^auteur_[0-9a-f]{12}$")
        self.assertTrue(is_pseudonym(a))

    def test_distinct(self):
        self.assertNotEqual(pseudonymize("Kabore", SALT), pseudonymize("Kaboré", SALT))  # accents conservés
        self.assertNotEqual(pseudonymize("Jean", SALT), pseudonymize("Jean", SALT + "autre"))  # dépend du sel

    def test_not_reversible_without_salt(self):
        import hashlib
        self.assertNotIn(hashlib.sha256(b"jean fictif").hexdigest()[:12], pseudonymize("Jean Fictif", SALT))

    def test_is_pseudonym(self):
        for value in ["auteur_123", "Jean", "auteur_ABCDEF123456", "xauteur_0123456789ab"]:
            self.assertFalse(is_pseudonym(value), value)


if __name__ == "__main__":
    unittest.main()
