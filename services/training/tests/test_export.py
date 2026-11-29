"""Export Kaggle (ajout de Claude, 2026-11-06) : entraînement seul, minimal, audité.

Correctifs T11 (2026-11-13) couverts ici :

1. motifs e-mail/téléphone **partagés** (``fasopulse_common.pii``) : un
   commentaire d'entraînement qui contient ``07 12 34 56`` ou
   ``06 12 34 56 78`` fait refuser l'export ;
2. ``articles.jsonl`` lu par ``data._load_unusable_posts`` : ligne tronquée au
   milieu d'un accent, ligne JSON valide qui n'est pas un objet (``null``,
   ``[]``) → ignorées et comptées, jamais un plantage ;
3. réponse dont le parent n'est pas dans le fil exporté → ``parent_id=None``
   **et** ``depth=0``, comptée dans ``parents_absents`` ;
4. élément de plan sans ``post_id`` → ignoré et compté, pas de ``KeyError`` ;
5. paquet vide (0 annotation d'entraînement) → ``ExportError``, aucun zip ;
6. écriture atomique (``<out>.tmp`` puis ``os.replace``) : une erreur pendant
   l'écriture ne laisse rien à l'emplacement final ;
7. rapport CLI : comptes affichés, message lisible pour toute ``ExportError``.

Toutes les données sont **inventées** (aucun contenu de ``data/``).
"""
import io
import json
import tempfile
import unittest
import unittest.mock as mock
import zipfile
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

from fasopulse_common import Annotation, Comment, Post, write_jsonl
from fasopulse_training.cli import main as cli_main
from fasopulse_training.data import load_examples
from fasopulse_training.export import ExportError, audit_bundle, export_kaggle

REPO = Path(__file__).resolve().parents[3]
A1, A2 = "auteur_" + "0123456789ab", "auteur_" + "ba9876543210"
T0 = datetime(2026, 10, 1, tzinfo=timezone.utc)

#: Adresse d'exemple construite (jamais littérale dans le dépôt).
COURRIEL_FACTICE = "jean" + chr(64) + "exemple.org"


def build(root: Path, train_text: str = "Je soutiens la mesure",
          extra_comments: tuple = (), extra_annotations: tuple = (),
          second_train: bool = False) -> Path:
    """Écrit un mini-jeu inventé : 1 article test, 1 (ou 2) articles train."""
    corpus = root / "data" / "anonymized" / "c1"
    posts = [Post("lefaso:1", "lefaso", "Titre test", "nested", text="Texte d'article", url="https://exemple.org/1",
                  published_at=T0, section_id="2", section_path=("Actualités", "Politique")),
             Post("lefaso:2", "lefaso", "Titre entraînement", "nested", text="Autre texte", published_at=T0,
                  section_id="4", section_path=("Actualités", "Société"))]
    comments = [Comment("lefaso:1:10", "lefaso:1", "Commentaire du test", depth=0, author=A1, created_at=T0),
                Comment("lefaso:2:20", "lefaso:2", train_text, depth=0, author=A1, created_at=T0, created_at_raw="1 oct."),
                Comment("lefaso:2:21", "lefaso:2", "Réponse contre", parent_id="lefaso:2:20", depth=1, author=A2)]
    plan_articles = [
        {"post_id": "lefaso:1", "split": "test", "corpus": "c1", "n_comments": 1, "section": "2"},
        {"post_id": "lefaso:2", "split": "train", "corpus": "c1", "n_comments": 2, "section": "4"}]
    annotations = [
        Annotation("lefaso:1:10", "A1", "neutre", annotated_at=T0),
        Annotation("lefaso:2:20", "A1", "favorable", annotated_at=T0),
        Annotation("lefaso:2:21", "A1", "defavorable", ironie=True, annotated_at=T0)]
    if second_train:
        # Deuxième article d'entraînement : permet de vérifier qu'un article
        # inexploitable est écarté alors que le paquet reste exportable.
        posts.append(Post("lefaso:3", "lefaso", "Titre secondaire", "nested", text="Texte en trop",
                          published_at=T0, section_id="5", section_path=("Actualités", "Économie")))
        comments.append(Comment("lefaso:3:30", "lefaso:3", "Commentaire secondaire", depth=0, author=A2))
        plan_articles.append({"post_id": "lefaso:3", "split": "train", "corpus": "c1",
                              "n_comments": 1, "section": "5"})
        extra_annotations = tuple(extra_annotations) + (Annotation("lefaso:3:30", "A1", "neutre"),)
    comments.extend(extra_comments)
    annotations.extend(extra_annotations)

    write_jsonl(corpus / "posts.jsonl", posts)
    write_jsonl(corpus / "comments.jsonl", comments)
    ann = root / "data" / "annotation"
    ann.mkdir(parents=True)
    plan = {"sources": [str(corpus)], "articles": plan_articles}
    (ann / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    write_jsonl(ann / "annotations.jsonl", annotations)
    (ann / "articles.jsonl").write_text(json.dumps({"post_id": "lefaso:2", "annotator": "A1", "target": "cible secrète",
                                                    "unusable": False}) + "\n", encoding="utf-8")
    return ann


def lignes_du_paquet(out_zip: Path, membre: str) -> list[dict]:
    """Relit un JSONL du paquet produit (aucun accès à ``data/``)."""
    with zipfile.ZipFile(out_zip) as zf:
        contenu = zf.read(f"fasopulse_kaggle/{membre}").decode("utf-8")
    return [json.loads(ligne) for ligne in contenu.splitlines() if ligne.strip()]


class ExportTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_bundle_is_train_only_minimal_and_reloadable(self):
        ann = build(self.root)
        out = self.root / "out" / "paquet.zip"
        report = export_kaggle(ann, out, REPO)
        self.assertEqual((report["articles"], report["commentaires"], report["annotations"]), (1, 2, 2))
        with zipfile.ZipFile(out) as zf:
            names = zf.namelist()
            data = "".join(zf.read(n).decode("utf-8") for n in names if "/data/" in n)
            zf.extractall(self.root / "x")
        self.assertIn("fasopulse_kaggle/KAGGLE.md", names)
        self.assertIn("fasopulse_kaggle/code/libs/common/pyproject.toml", names)
        self.assertIn("fasopulse_kaggle/code/services/training/src/fasopulse_training/train.py", names)
        for interdit in ("lefaso:", "auteur_", "Commentaire du test", "Texte d'article", "exemple.org",
                         "2026-10-01", "1 oct.", "cible secrète"):
            self.assertNotIn(interdit, data, interdit)
        ex = load_examples(self.root / "x" / "fasopulse_kaggle" / "data" / "annotation", version="v2")
        self.assertEqual(len(ex["train"]), 2)
        self.assertEqual(len(ex["test"]), 0)
        self.assertEqual({e.label for e in ex["train"]}, {0, 1})  # favorable, défavorable
        self.assertTrue(any("Je soutiens" in e.context for e in ex["train"]))  # parent conservé pour v2

    def test_unusable_articles_not_exported(self):
        ann = build(self.root, second_train=True)
        with (ann / "articles.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"post_id": "lefaso:2", "annotator": "A1", "unusable": True}) + "\n")
        out = self.root / "p.zip"
        report = export_kaggle(ann, out, REPO)
        self.assertEqual((report["articles"], report["commentaires"]), (1, 1))
        self.assertEqual(report["annotations"], 1)
        textes = [c["text"] for c in lignes_du_paquet(out, "data/anonymized/train/comments.jsonl")]
        self.assertNotIn("Je soutiens la mesure", textes)  # article inexploitable exclu
        self.assertIn("Commentaire secondaire", textes)    # l'autre article reste exporté

    def test_refuses_contacts(self):
        ann = build(self.root, train_text="écrivez à " + COURRIEL_FACTICE)
        with self.assertRaisesRegex(ExportError, "e-mail"):
            export_kaggle(ann, self.root / "p.zip", REPO)
        self.assertFalse((self.root / "p.zip").exists())

    # --- T11 §4.3.1 : motifs partagés avec libs/common/pii -------------------
    def test_refuse_telephone_burkina_huit_chiffres(self):
        """``07 12 34 56`` : absent de l'ancien motif local de l'export."""
        ann = build(self.root, train_text="rappelez le 07 12 34 56")
        with self.assertRaisesRegex(ExportError, "téléphone"):
            export_kaggle(ann, self.root / "p.zip", REPO)
        self.assertFalse((self.root / "p.zip").exists())

    def test_refuse_telephone_france_dix_chiffres(self):
        """``06 12 34 56 78`` : absent de l'ancien motif local de l'export."""
        ann = build(self.root, train_text="rappelez le 06 12 34 56 78")
        with self.assertRaisesRegex(ExportError, "téléphone"):
            export_kaggle(ann, self.root / "p.zip", REPO)
        self.assertFalse((self.root / "p.zip").exists())

    # --- T11 §4.3.2 : articles.jsonl lu par la fonction de T1 ----------------
    def test_articles_jsonl_tronque_au_milieu_d_un_accent(self):
        ann = build(self.root)
        # Ligne valide puis coupée en pleine écriture, au milieu du « é » (0xC3 0xA9).
        ligne = json.dumps({"post_id": "lefaso:1", "annotator": "A1", "note": "café"},
                           ensure_ascii=False).encode("utf-8")
        self.assertEqual(ligne[-4:-2], b"\xc3\xa9")  # le « é » est bien coupé par la troncature
        (ann / "articles.jsonl").write_bytes(ligne[:-3])
        report = export_kaggle(ann, self.root / "p.zip", REPO)
        self.assertEqual(report["lignes_illisibles_articles"], 1)
        self.assertEqual(report["lignes_illisibles_ignorees"], 1)
        self.assertEqual((report["articles"], report["commentaires"]), (1, 2))

    def test_articles_jsonl_valeur_valide_mais_pas_un_objet(self):
        ann = build(self.root)
        with (ann / "articles.jsonl").open("a", encoding="utf-8") as fh:
            fh.write("null\n[]\n")
        report = export_kaggle(ann, self.root / "p.zip", REPO)
        self.assertEqual(report["lignes_illisibles_articles"], 2)
        self.assertEqual((report["articles"], report["commentaires"], report["annotations"]), (1, 2, 2))

    # --- T11 §4.3.3 : parent absent remis à la racine ------------------------
    def test_parent_absent_remis_a_la_racine(self):
        orpheline = Comment("lefaso:2:22", "lefaso:2", "Réponse orpheline",
                            parent_id="lefaso:2:99", depth=1)
        ann = build(self.root, extra_comments=(orpheline,),
                    extra_annotations=(Annotation("lefaso:2:22", "A1", "neutre"),))
        out = self.root / "p.zip"
        report = export_kaggle(ann, out, REPO)
        self.assertEqual(report["parents_absents"], 1)
        self.assertEqual(report["commentaires"], 3)
        rendus = {ligne["text"]: ligne
                  for ligne in lignes_du_paquet(out, "data/anonymized/train/comments.jsonl")}
        self.assertIsNone(rendus["Réponse orpheline"]["parent_id"])
        self.assertEqual(rendus["Réponse orpheline"]["depth"], 0)
        # La réponse dont le parent EST dans le fil garde sa filiation.
        self.assertIsNotNone(rendus["Réponse contre"]["parent_id"])
        self.assertEqual(rendus["Réponse contre"]["depth"], 1)

    def test_reponses_d_une_orpheline_recalculees(self):
        # Relecture T11 : la réponse à une orpheline passait de depth 2 à un
        # parent de depth 0 — fil contraire au contrat (depth = parent + 1).
        orpheline = Comment("lefaso:2:22", "lefaso:2", "Réponse orpheline",
                            parent_id="lefaso:2:99", depth=1)
        petite = Comment("lefaso:2:23", "lefaso:2", "Réponse à l'orpheline",
                         parent_id="lefaso:2:22", depth=2)
        ann = build(self.root, extra_comments=(orpheline, petite),
                    extra_annotations=(Annotation("lefaso:2:23", "A1", "neutre"),))
        out = self.root / "p.zip"
        report = export_kaggle(ann, out, REPO)
        self.assertEqual(report["parents_absents"], 1)
        rendus = {ligne["text"]: ligne
                  for ligne in lignes_du_paquet(out, "data/anonymized/train/comments.jsonl")}
        self.assertEqual(rendus["Réponse orpheline"]["depth"], 0)
        self.assertEqual(rendus["Réponse à l'orpheline"]["depth"], 1)
        self.assertIsNotNone(rendus["Réponse à l'orpheline"]["parent_id"])

    # --- T11 §4.3.4 : plan incomplet ----------------------------------------
    def test_element_de_plan_sans_post_id_ignore(self):
        ann = build(self.root)
        plan_path = ann / "plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        plan["articles"].append({"split": "train", "corpus": "c1", "n_comments": 0})
        plan["articles"].append({"post_id": "", "split": "test"})
        plan_path.write_text(json.dumps(plan), encoding="utf-8")
        report = export_kaggle(ann, self.root / "p.zip", REPO)
        self.assertEqual(report["plan_sans_post_id"], 2)
        self.assertEqual((report["articles"], report["commentaires"], report["annotations"]), (1, 2, 2))

    # --- T11 §4.3.5 : paquet vide -------------------------------------------
    def test_paquet_vide_refuse_sans_ecrire_de_zip(self):
        ann = build(self.root)
        with (ann / "articles.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"post_id": "lefaso:2", "annotator": "A1", "unusable": True}) + "\n")
        out = self.root / "out" / "p.zip"
        with self.assertRaisesRegex(ExportError, "aucune annotation d'entraînement"):
            export_kaggle(ann, out, REPO)
        self.assertFalse(out.exists())
        self.assertEqual(list(out.parent.glob("*.tmp")), [])

    # --- T11 §4.3.6 : écriture atomique -------------------------------------
    def test_erreur_pendant_l_ecriture_ne_laisse_aucun_fichier(self):
        ann = build(self.root)
        out = self.root / "out" / "p.zip"
        with mock.patch.object(zipfile.ZipFile, "write",
                               side_effect=OSError("disque plein (simulé)")):
            with self.assertRaises(OSError):
                export_kaggle(ann, out, REPO)
        self.assertFalse(out.exists(), "aucun fichier à l'emplacement final")
        self.assertEqual(list(out.parent.glob("*.tmp")), [], "le .tmp est supprimé")

    def test_audit_refuses_test_and_identifiers(self):
        plan = {"articles": [{"post_id": "p0001", "split": "train"}]}
        post = Post("lefaso:9", "lefaso", "t", "flat")
        with self.assertRaisesRegex(ExportError, "article du test"):
            audit_bundle(plan, [], [], [], {"lefaso:1"}, {"lefaso:1"})
        with self.assertRaisesRegex(ExportError, "identifiant d'origine"):
            audit_bundle(plan, [post], [], [], set(), set())


class CliExportTests(unittest.TestCase):
    """T11 §4.3.7 — rapport de la CLI (comptes) et erreurs lisibles."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_rapport_affiche_les_comptes(self):
        ann = build(self.root)
        with (ann / "articles.jsonl").open("a", encoding="utf-8") as fh:
            fh.write("null\n")  # une ligne illisible de plus (comptée)
        out = self.root / "p.zip"
        tampon = io.StringIO()
        with redirect_stdout(tampon):
            code = cli_main(["export-kaggle", "--annotation-dir", str(ann),
                             "--out", str(out), "--repo-root", str(REPO)])
        self.assertEqual(code, 0)
        sortie = tampon.getvalue()
        self.assertIn("lignes illisibles ignorées : 1", sortie)
        self.assertIn("articles 1", sortie)
        self.assertIn("parent absent", sortie)
        self.assertIn("sans post_id", sortie)

    def test_erreur_export_lisible(self):
        ann = build(self.root, train_text="rappelez le 07 12 34 56")
        out = self.root / "p.zip"
        tampon = io.StringIO()
        with redirect_stderr(tampon):
            code = cli_main(["export-kaggle", "--annotation-dir", str(ann),
                             "--out", str(out), "--repo-root", str(REPO)])
        self.assertEqual(code, 2)
        erreur = tampon.getvalue()
        self.assertIn("ERREUR : export impossible", erreur)
        self.assertIn("téléphone", erreur)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
