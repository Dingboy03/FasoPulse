"""Tests des motifs de coordonnées partagés (données inventées)."""
import unittest

from fasopulse_common.pii import EMAIL_RE, PHONE_RE, URL_RE, count_contacts

AT = chr(64)


class PhoneTests(unittest.TestCase):
    def test_formats_reconnus(self):
        for texte in ("+226 70 12 34 56", "00226 70123456", "70 12 34 56", "70123456",
                      "07 12 34 56", "06 12 34 56 78", "0612345678"):
            with self.subTest(texte=texte):
                self.assertEqual(len(PHONE_RE.findall(f"appelez le {texte} svp")), 1)

    def test_pas_d_annee_ni_montant(self):
        for texte in ("en 2015", "1 500 000 FCFA", "le 12/03/2020", "article 0712"):
            with self.subTest(texte=texte):
                self.assertEqual(PHONE_RE.findall(texte), [])


class EmailUrlTests(unittest.TestCase):
    def test_email(self):
        self.assertEqual(len(EMAIL_RE.findall("ecrire a jean" + AT + "exemple.org merci")), 1)

    def test_url(self):
        self.assertEqual(len(URL_RE.findall("voir www.exemple.org et https://exemple.org/a")), 2)

    def test_count_contacts(self):
        texte = "jean" + AT + "exemple.org ou 07 12 34 56"
        self.assertEqual(count_contacts(texte), {"emails": 1, "phones": 1})


if __name__ == "__main__":
    unittest.main()
