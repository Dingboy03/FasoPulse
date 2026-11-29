"""Étape 5 — le serveur local qui relie la page web aux fichiers.

``http.server`` de la bibliothèque standard, écoute **uniquement** sur
``127.0.0.1`` (rien n'est accessible depuis le réseau). Une seule page
(``static/index.html`` + ``app.js``) et une petite API JSON :

| Méthode | Chemin | Rôle |
|---|---|---|
| GET  | ``/api/state``          | liste des articles du plan, progression, article où reprendre |
| GET  | ``/api/article?i=N``    | l'article N, ses commentaires (avec le parent des réponses) et les annotations déjà faites |
| POST | ``/api/annotate``       | ``{comment_id, position, ironie, toxique}`` → enregistre |
| POST | ``/api/note``           | ``{post_id, target, unusable}`` → note d'article |
| GET  | ``/api/stats``          | statistiques (voir ``stats.py``) |

Les textes sont envoyés tels quels et **affichés avec ``textContent``** côté page
(jamais interprétés comme du HTML) : un commentaire contenant du code ne peut
rien exécuter.

Deux garde-fous d'entrée : l'en-tête ``Host`` doit désigner la machine locale
(ni domaine, ni autre port), et un ``Content-Length`` annoncé doit être un
nombre de chiffres. Sinon la requête est refusée sans que son corps soit lu.
"""
from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlparse

from fasopulse_common import POSITIONS, SchemaError

from .corpus import Corpus
from .plan import PlanItem
from .stats import article_progress, compute_stats
from .store import AnnotationStore

STATIC = Path(__file__).parent / "static"
_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}
MAX_BODY = 64 * 1024


class App:
    """État partagé du serveur (un seul annotateur à la fois)."""

    def __init__(self, plan: list[PlanItem], corpus: Corpus, store: AnnotationStore) -> None:
        self.plan, self.corpus, self.store = plan, corpus, store
        self.lock = Lock()
        self.comment_ids = {c.comment_id for it in plan for c in corpus.comments.get(it.post_id, [])}
        self.post_ids = {it.post_id for it in plan}

    def state(self) -> dict:
        """Vue d'ensemble pour l'interface : avancement par article et article de reprise."""
        articles, resume = [], None
        for i, it in enumerate(self.plan):
            prog = article_progress(it, self.corpus, self.store)
            if resume is None and not prog["complete"]:
                resume = i
            articles.append({"index": i, "post_id": it.post_id, "split": it.split,
                             "title": self.corpus.posts[it.post_id].title, **prog})
        return {"annotator": self.store.annotator, "articles": articles,
                "resume": resume if resume is not None else max(len(self.plan) - 1, 0),
                "positions": [{"value": p.value, "label": p.label} for p in POSITIONS]}

    def article(self, i: int) -> dict:
        """Contenu complet de l'article ``i`` du plan : post, note, commentaires et annotations."""
        it = self.plan[i]
        post = self.corpus.posts[it.post_id]
        thread = self.corpus.comments.get(it.post_id, [])
        by_id = {c.comment_id: c for c in thread}
        note = self.store.notes.get(it.post_id)
        comments = []
        for c in thread:
            ann = self.store.annotations.get(c.comment_id)
            parent = by_id.get(c.parent_id) if c.parent_id else None
            comments.append({
                "comment_id": c.comment_id, "text": c.text, "depth": c.depth or 0,
                "author": c.author, "created_at": c.created_at.isoformat() if c.created_at else None,
                "parent": {"author": parent.author, "text": parent.text} if parent else None,
                "annotation": None if ann is None else {"position": ann.position.value,
                                                         "ironie": ann.ironie, "toxique": ann.toxique},
            })
        return {
            "index": i, "count": len(self.plan), "split": it.split,
            "post": {"post_id": post.post_id, "title": post.title, "text": post.text or "",
                     "url": post.url, "section": " > ".join(post.section_path),
                     "published_at": post.published_at.isoformat() if post.published_at else None,
                     "hierarchy": post.hierarchy.value},
            "note": None if note is None else note.to_dict(),
            "comments": comments,
        }


def make_handler(app: App):
    """Fabrique la classe de gestionnaire HTTP liée à l'état ``app``."""
    class Handler(BaseHTTPRequestHandler):
        """Gestionnaire HTTP local : fichiers statiques, API JSON de lecture et d'annotation."""
        server_version = "FasoPulseAnnotation/0.1"

        def log_message(self, fmt, *args):  # pas de journal de requêtes (il contiendrait des ids)
            """Journal de requêtes désactivé (il contiendrait des identifiants)."""
            pass

        def _send(self, status: int, body: bytes, ctype: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, status: int = 200) -> None:
            self._send(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _error(self, status: int, message: str) -> None:
            self._json({"error": message}, status)

        def _host_accepte(self) -> bool:
            """L'en-tête ``Host`` désigne-t-il exactement cette machine et ce port ?

            Protège du « DNS rebinding » : un nom de domaine qui résout vers
            127.0.0.1, ou un autre port local, n'est pas accepté. Le port est
            celui du serveur réellement à l'écoute (il peut être choisi par
            l'OS, ``port=0``, comme dans les tests).
            """
            port = self.server.server_address[1]
            return self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def _refuser(self, status: int, message: str) -> None:
            """Refus sans lire le corps ; la connexion est fermée ensuite.

            Fermer évite qu'un corps non lu soit interprété comme la requête
            suivante si le client garde la connexion ouverte.
            """
            self.close_connection = True
            self._error(status, message)

        def do_GET(self):
            """Sert l'interface, l'état, les statistiques et le contenu d'un article."""
            if not self._host_accepte():
                return self._refuser(403, "hôte non autorisé")
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self._static("index.html")
            if url.path.startswith("/static/"):
                return self._static(url.path[len("/static/"):])
            with app.lock:
                if url.path == "/api/state":
                    return self._json(app.state())
                if url.path == "/api/stats":
                    return self._json(compute_stats(app.plan, app.corpus, app.store))
                if url.path == "/api/article":
                    try:
                        i = int(parse_qs(url.query).get("i", ["0"])[0])
                    except ValueError:
                        return self._error(400, "i entier attendu")
                    if not 0 <= i < len(app.plan):
                        return self._error(404, "article hors plan")
                    return self._json(app.article(i))
            self._error(404, "introuvable")

        def _static(self, name: str):
            path = (STATIC / name).resolve()
            if STATIC.resolve() not in path.parents or not path.is_file():
                return self._error(404, "introuvable")
            self._send(200, path.read_bytes(), _TYPES.get(path.suffix, "application/octet-stream"))

        def do_POST(self):
            """Enregistre une annotation (``/api/annotate``) ou une note d'article (``/api/note``)."""
            if not self._host_accepte():
                return self._refuser(403, "hôte non autorisé")
            brut = (self.headers.get("Content-Length") or "").strip()
            if brut and not (brut.isascii() and brut.isdigit()):
                return self._refuser(400, "en-tête Content-Length invalide")
            length = int(brut) if brut else 0
            if length > MAX_BODY:
                return self._error(413, "requête trop grosse")
            if not (self.headers.get("Content-Type") or "").startswith("application/json"):
                return self._error(415, "JSON attendu")
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                return self._error(400, "JSON invalide")
            path = urlparse(self.path).path
            with app.lock:
                if path == "/api/annotate":
                    cid = data.get("comment_id")
                    if cid not in app.comment_ids:
                        return self._error(404, "commentaire hors plan")
                    try:
                        ann = app.store.annotate(cid, data.get("position"), bool(data.get("ironie")), bool(data.get("toxique")))
                    except SchemaError as exc:
                        return self._error(400, str(exc))
                    return self._json({"ok": True, "position": ann.position.value})
                if path == "/api/note":
                    pid = data.get("post_id")
                    if pid not in app.post_ids:
                        return self._error(404, "article hors plan")
                    note = app.store.note(pid, data.get("target") or "", bool(data.get("unusable")))
                    return self._json({"ok": True, "note": note.to_dict()})
            self._error(404, "introuvable")

    return Handler


def serve(app: App, port: int = 8765) -> ThreadingHTTPServer:
    """Crée le serveur (non démarré) ; ``serve_forever()`` le lance."""
    return ThreadingHTTPServer(("127.0.0.1", port), make_handler(app))
