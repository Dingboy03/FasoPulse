import unittest
from collections import Counter

from fasopulse_anonymizer.scrub import NameMasker, scrub_contacts

from . import mail


class ContactTests(unittest.TestCase):
    def scrub(self, text):
        counts = Counter()
        return scrub_contacts(text, counts), counts

    def test_email_url(self):
        text, c = self.scrub(f"Écrivez à {mail()} ou voyez https://exemple.org/page?x=1.")
        self.assertEqual(text, "Écrivez à [EMAIL] ou voyez [URL].")
        self.assertEqual((c["email"], c["url"]), (1, 1))
        self.assertEqual(self.scrub("site www.exemple.org, merci")[0], "site [URL], merci")

    def test_phones(self):
        for phone in ["+226 70 12 34 56", "00226 76123456", "70 12 34 56", "70123456", "07 12 34 56",
                      "06 12 34 56 78", "+226 05-12-34-56"]:
            self.assertEqual(self.scrub(f"appelez le {phone} svp")[0], "appelez le [TEL] svp", phone)

    def test_not_phones(self):
        for text in ["en 2025", "1 500 000 FCFA", "le 12/10/2026", "50 000 000 de francs", "article 150024",
                     "loi 012-2026", "les 20 et 25 octobre", "01234567"]:
            self.assertEqual(self.scrub(text)[0], text, text)


class NameMaskerTests(unittest.TestCase):
    def setUp(self):
        self.masker = NameMasker(["Le président Kaboré a parlé.", "Le ministre a répondu."])

    def mask(self, text, names, article=""):
        counts = Counter()
        return self.masker.mask(text, self.masker.maskable(names, article), counts), counts

    def test_masks_commenter_names(self):
        text, c = self.mask("Merci wendkouni Fictif, je réponds à Zoodo.", ["Wendkouni Fictif", "Zoodo"])
        self.assertEqual(text, "Merci [PSEUDO], je réponds à [PSEUDO].")
        self.assertEqual(c["pseudo"], 2)

    def test_longest_first(self):
        text, _ = self.mask("Jean Zoodo et Jean", ["Jean", "Jean Zoodo"])
        self.assertEqual(text, "[PSEUDO] et [PSEUDO]")

    def test_whole_words_only(self):
        text, _ = self.mask("Les Zoodorés et zoodo.", ["Zoodo"])
        self.assertEqual(text, "Les Zoodorés et [PSEUDO].")

    def test_keeps_common_words(self):
        for pseudo, text in [("Merci", "Merci pour l'article"), ("Lui", "Lui seul sait"),
                             ("Patriote", "Un vrai patriote"), ("Ka", "Ka dit oui")]:
            self.assertEqual(self.mask(text, [pseudo])[0], text, pseudo)

    def test_keeps_names_present_in_article(self):
        text = "Kaboré a raison"
        self.assertEqual(self.mask(text, ["Kaboré"], article="Le président Kaboré a parlé.")[0], text)

    def test_document_frequency(self):
        texts = ["un article sur la sagesse"] * 3 + ["autre sujet"] * 197  # « sagesse » : 1,5 % des articles
        masker = NameMasker(texts)
        self.assertTrue(masker.is_common("sagesse"))
        self.assertFalse(masker.is_common("wendkouni"))
        self.assertFalse(NameMasker(texts[:50]).is_common("sujet"))  # trop peu d'articles : pas de seuil


if __name__ == "__main__":
    unittest.main()
