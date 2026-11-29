"""Fil synthétique commun aux tests."""
from fasopulse_common import Comment, Hierarchy, Post, Source

POST_NESTED = Post(post_id="lefaso:1", source=Source.LEFASO, title="Titre  synthétique\nA", hierarchy=Hierarchy.NESTED)
POST_FLAT = Post(post_id="lefaso:2", source="lefaso", title="Titre synthétique B", hierarchy="flat")


def nested_comments(with_depth=True):
    """c1 (racine) ← c2 ← c3 ; c4 racine. Ordre volontairement mélangé."""
    d = (lambda n: n) if with_depth else (lambda n: None)
    return [
        Comment("lefaso:1:3", "lefaso:1", "Réponse niveau deux", parent_id="lefaso:1:2", depth=d(2)),
        Comment("lefaso:1:1", "lefaso:1", "Commentaire racine un", depth=d(0)),
        Comment("lefaso:1:2", "lefaso:1", "Réponse   niveau\tun", parent_id="lefaso:1:1", depth=d(1)),
        Comment("lefaso:1:4", "lefaso:1", "Commentaire racine deux", depth=d(0)),
    ]


def flat_comments():
    return [Comment(f"lefaso:2:{i}", "lefaso:2", f"Commentaire plat {i}") for i in range(3)]
