"""Petit corpus anonymisé inventé : 1 article dense récent (fils), 1 ancien dense, 3 petits."""
from datetime import datetime, timezone
from pathlib import Path

from fasopulse_common import Comment, Post, write_jsonl

A = "auteur_" + "0123456789ab"
B = "auteur_" + "ba9876543210"


def make_corpus(directory: Path, name: str = "anon") -> Path:
    d = Path(directory) / name
    posts = [
        Post("lefaso:1", "lefaso", "Article récent dense", "nested", text="Texte un.", section_id="2",
             section_path=("Actualités", "Politique"), published_at=datetime(2026, 10, 1, tzinfo=timezone.utc)),
        Post("lefaso:2", "lefaso", "Article ancien dense", "flat", text="Texte deux.", section_id="4",
             published_at=datetime(2015, 8, 27, tzinfo=timezone.utc)),
        Post("lefaso:3", "lefaso", "Petit A", "nested", section_id="5"),
        Post("lefaso:4", "lefaso", "Petit B", "nested", section_id="5"),
        Post("lefaso:5", "lefaso", "Sans commentaire", "nested", section_id="7"),
    ]
    comments = [Comment("lefaso:1:1", "lefaso:1", "<b>Racine</b> un", depth=0, author=A)]
    comments += [Comment(f"lefaso:1:{i}", "lefaso:1", f"Réponse {i}", parent_id="lefaso:1:1", depth=1, author=B)
                 for i in range(2, 5)]
    comments += [Comment(f"lefaso:2:{i}", "lefaso:2", f"Ancien {i}", author=A) for i in range(5)]
    comments += [Comment("lefaso:3:1", "lefaso:3", "Petit", depth=0, author=None),
                 Comment("lefaso:4:1", "lefaso:4", "Petit", depth=0, author=B),
                 Comment("lefaso:4:2", "lefaso:4", "Petit", depth=0, author=A)]
    write_jsonl(d / "posts.jsonl", posts)
    write_jsonl(d / "comments.jsonl", comments)
    return d
