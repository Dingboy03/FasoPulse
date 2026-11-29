"""Correctifs T10 — en-tête ``Host`` (anti-DNS-rebinding) et ``Content-Length`` invalide.

Deux protections du serveur local, testées avec des requêtes **brutes sur socket**
(``http.client``/``urllib`` ajoutent toujours un ``Host`` : impossible de tester
son absence autrement) et des données inventées (``tests/fixtures.py``).

Depuis la racine du dépôt :
    python -m unittest discover -s services/annotation/tests -t services/annotation
"""
import json
import socket
import tempfile
import threading
import unittest
from pathlib import Path

from fasopulse_annotation.corpus import load_corpora
from fasopulse_annotation.plan import PlanConfig, build_plan
from fasopulse_annotation.server import App, serve
from fasopulse_annotation.store import AnnotationStore

from .fixtures import make_corpus


def requete_brute(port: int, octets: bytes) -> bytes:
    """Envoie des octets tels quels (aucun en-tête ajouté) et rend la réponse complète.

    Le serveur ferme la connexion après chaque réponse (HTTP/1.0) : on lit
    jusqu'à la fin. Le délai de garde évite qu'un serveur qui attend un corps
    fasse bloquer la suite de tests.
    """
    with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
        sock.sendall(octets)
        morceaux = []
        while morceau := sock.recv(4096):
            morceaux.append(morceau)
    return b"".join(morceaux)


def statut(reponse: bytes) -> int:
    """Code HTTP de la première ligne de la réponse."""
    return int(reponse.split(b"\r\n", 1)[0].split(b" ")[1])


def corps_json(reponse: bytes) -> dict:
    """Corps JSON (le serveur renvoie toujours ``{"error": ...}`` sur ses refus)."""
    return json.loads(reponse.split(b"\r\n\r\n", 1)[1])


class CorrectifsT10Tests(unittest.TestCase):
    """Le port est choisi par l'OS (``port=0``) : le contrôle doit le lire du serveur."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        corpus = load_corpora([make_corpus(tmp)])
        plan = build_plan(corpus, PlanConfig(n_test=1, test_min_comments=4))
        cls.store = AnnotationStore(tmp / "ann", "A1")
        cls.server = serve(App(plan, corpus, cls.store), port=0)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls._tmp.cleanup()

    def entete(self, host):
        """Bloc d'en-têtes d'une requête GET ; ``host=None`` omet réellement ``Host``."""
        hote = b"" if host is None else f"Host: {host}\r\n".encode()
        return b"GET /api/state HTTP/1.0\r\n" + hote + b"\r\n"

    # --- point 1 : en-tête Host -------------------------------------------------

    def test_host_correct_200(self):
        """Les deux formes admises, avec le port réellement à l'écoute (pas 8765 en dur)."""
        for hote in (f"127.0.0.1:{self.port}", f"localhost:{self.port}"):
            with self.subTest(hote=hote):
                self.assertEqual(statut(requete_brute(self.port, self.entete(hote))), 200)

    def test_host_etranger_403(self):
        """Un nom de domaine (DNS rebinding) et un mauvais port sont refusés."""
        for hote in ("exemple.org", f"127.0.0.1:{self.port + 1}", f"localhost:{self.port + 1}"):
            with self.subTest(hote=hote):
                reponse = requete_brute(self.port, self.entete(hote))
                self.assertEqual(statut(reponse), 403)
                self.assertEqual(corps_json(reponse), {"error": "hôte non autorisé"})

    def test_host_absent_403(self):
        """Aucun en-tête ``Host`` (requête brute) : refus, pas de traitement."""
        reponse = requete_brute(self.port, self.entete(None))
        self.assertEqual(statut(reponse), 403)
        self.assertEqual(corps_json(reponse), {"error": "hôte non autorisé"})

    def test_post_host_absent_403(self):
        """Le contrôle vaut aussi pour POST : le corps est annoncé puis ignoré."""
        requete = (b"POST /api/note HTTP/1.0\r\nContent-Type: application/json\r\n"
                   b"Content-Length: 2\r\n\r\n{}")
        reponse = requete_brute(self.port, requete)
        self.assertEqual(statut(reponse), 403)
        self.assertEqual(corps_json(reponse), {"error": "hôte non autorisé"})

    def test_post_host_etranger_403(self):
        requete = (f"POST /api/annotate HTTP/1.0\r\nHost: exemple.org\r\n"
                   f"Content-Type: application/json\r\nContent-Length: 2\r\n\r\n{{}}").encode()
        self.assertEqual(statut(requete_brute(self.port, requete)), 403)

    # --- point 2 : Content-Length ------------------------------------------------

    def post_annotate(self, longueur):
        """POST minimal ; ``longueur=None`` omet ``Content-Length``."""
        entete = "" if longueur is None else f"Content-Length: {longueur}\r\n"
        return (f"POST /api/annotate HTTP/1.0\r\nHost: 127.0.0.1:{self.port}\r\n"
                f"Content-Type: application/json\r\n{entete}\r\n").encode()

    def test_content_length_negatif_400(self):
        """``-1`` : refus sans lecture du corps (aucun octet n'est envoyé après les en-têtes)."""
        reponse = requete_brute(self.port, self.post_annotate("-1"))
        self.assertEqual(statut(reponse), 400)
        self.assertEqual(corps_json(reponse), {"error": "en-tête Content-Length invalide"})

    def test_content_length_non_numerique_400(self):
        for valeur in ("abc", "1_0", "-0", "12.5"):
            with self.subTest(valeur=valeur):
                reponse = requete_brute(self.port, self.post_annotate(valeur))
                self.assertEqual(statut(reponse), 400)
                self.assertEqual(corps_json(reponse), {"error": "en-tête Content-Length invalide"})

    def test_content_length_absent_reste_tolere(self):
        """``Content-Length`` absent = 0 (comportement existant) : pas de 400."""
        reponse = requete_brute(self.port, self.post_annotate(None))
        self.assertEqual(statut(reponse), 404)  # corps vide → {} → commentaire hors plan
        self.assertEqual(corps_json(reponse), {"error": "commentaire hors plan"})


def lire_jusqu_a_fermeture(sock) -> bytes:
    """Lit toute la réponse jusqu'à la fermeture de la connexion.

    Une fermeture avec des octets non lus peut produire une réinitialisation
    (``ConnectionResetError`` / ``ConnectionAbortedError`` sous Windows) : les
    octets déjà reçus restent valables et sont rendus tels quels. Aucun délai
    n'est absorbé : si le serveur ne ferme pas, le délai de garde de la socket
    lève ``TimeoutError`` et le test échoue (une réponse absente ferait de toute
    façon échouer les assertions).
    """
    morceaux = []
    try:
        while morceau := sock.recv(4096):
            morceaux.append(morceau)
    except ConnectionError:
        pass
    return b"".join(morceaux)


def nombre_de_reponses(reponse: bytes) -> int:
    """Nombre de lignes de statut HTTP dans ce qui a été reçu."""
    return reponse.count(b"HTTP/1.")


def serveur_compteur(app, port=0):
    """Serveur identique à ``serve``, dont le handler compte les lectures de corps.

    ``rfile`` est le lecteur des octets reçus : les en-têtes passent par
    ``readline`` (délégué tel quel), le corps par ``read`` (compté). Compter à
    part prouve « 400 sans lecture du corps » **sans modifier le serveur** :
    la sous-classe ne fait que remplacer l'attribut d'instance ``rfile``.
    """

    serveur = serve(app, port)
    base = serveur.RequestHandlerClass
    compteur = {"lectures": 0}

    class HandlerCompteur(base):
        def setup(self):
            super().setup()
            vrai = self.rfile

            class LecteurCompte:
                def read(self, n=-1):
                    compteur["lectures"] += 1
                    return vrai.read(n)

                def __getattr__(self, nom):
                    return getattr(vrai, nom)

            self.rfile = LecteurCompte()

    serveur.RequestHandlerClass = HandlerCompteur
    return serveur, compteur


class ContentLengthSansLectureTests(unittest.TestCase):
    """Preuves fines du point 2 : le corps est réellement envoyé puis jamais lu.

    - store **non vide** au départ : « rien n'a été enregistré » est une
      comparaison utile, pas une tautologie sur un dictionnaire vide ;
    - compteur de lectures du corps : 0 lecture ;
    - une requête valide envoyée derrière le refus n'est pas traitée
      (fermeture de connexion), sans blocage : délai de garde court.
    """

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        tmp = Path(cls._tmp.name)
        corpus = load_corpora([make_corpus(tmp)])
        plan = build_plan(corpus, PlanConfig(n_test=1, test_min_comments=4))
        cls.store = AnnotationStore(tmp / "ann", "A1")
        # Témoin inventé déjà enregistré : la comparaison avant/après a un sens.
        cls.store.annotate("lefaso:1:2", "favorable", False, False)
        cls.server, cls.compteur = serveur_compteur(App(plan, corpus, cls.store), port=0)
        cls.port = cls.server.server_address[1]
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls._tmp.cleanup()

    def requete(self, longueur, corps=b"", suite=b"") -> bytes:
        """POST d'annotation avec un corps **réellement** envoyé après les en-têtes."""
        return (f"POST /api/annotate HTTP/1.0\r\nHost: 127.0.0.1:{self.port}\r\n"
                f"Content-Type: application/json\r\nContent-Length: {longueur}\r\n\r\n").encode() + corps + suite

    def envoyer(self, octets: bytes) -> bytes:
        """Envoie tout d'un coup ; délai de garde court (2 s) pour ne pas bloquer."""
        with socket.create_connection(("127.0.0.1", self.port), timeout=2) as sock:
            sock.sendall(octets)
            return lire_jusqu_a_fermeture(sock)

    def test_corps_non_lu_et_annotation_inchangee(self):
        """2 octets de corps envoyés : 400, **zéro** lecture, aucune écriture dans le store."""
        avant = dict(self.store.annotations)
        self.assertTrue(avant, "le store témoin doit être non vide")
        for longueur in ("abc", "-1"):
            with self.subTest(longueur=longueur):
                lectures = self.compteur["lectures"]
                reponse = self.envoyer(self.requete(longueur, b"{}"))
                self.assertEqual(statut(reponse), 400)
                self.assertEqual(corps_json(reponse), {"error": "en-tête Content-Length invalide"})
                self.assertEqual(self.compteur["lectures"] - lectures, 0, "le corps ne doit pas être lu")
                self.assertEqual(dict(self.store.annotations), avant, "aucune annotation enregistrée")
                self.assertEqual(self.store.annotations["lefaso:1:2"].position.value, "favorable")
                self.assertEqual(nombre_de_reponses(reponse), 1, "une seule réponse, pas de suite")

    def test_connexion_fermee_apres_le_refus(self):
        """Une requête valide placée derrière le refus ne reçoit pas de réponse."""
        valide = f"GET /api/state HTTP/1.0\r\nHost: 127.0.0.1:{self.port}\r\n\r\n".encode()
        reponse = self.envoyer(self.requete("abc", b"{}", suite=valide))
        self.assertEqual(nombre_de_reponses(reponse), 1, "la requête suivante ne doit pas être traitée")
        self.assertEqual(statut(reponse), 400)
        self.assertNotIn(b'"articles"', reponse)  # aucun corps de /api/state


if __name__ == "__main__":
    unittest.main()