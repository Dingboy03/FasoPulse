"""Générateur de pages au gabarit lefaso.net, avec un contenu inventé."""
from __future__ import annotations


def message(fid, text, author="Lecteur Fictif", date="18 novembre 2025\xa011:59", reply=False):
    chapo = f'par <span class=""><b >{author}</b></span>, ' if author else ""
    style = "font-size:16px; line-height:22px" + ("; border-left:solid 10px #145A32" if reply else "")
    return (
        f'<div class="forum-message" style="{style}">'
        f'<div class="forum-chapo">{chapo}<font color="#949494">{date}</font></div>'
        f'<div class="forum-texte"><div class="ugccmt-commenttext">{text}</div>'
        f'<div><div><a href="spip.php?page=forum-reponse&id_article=900001&id_forum={fid}" '
        f'rel="noindex nofollow" id="{fid}">Répondre à ce message</a></div></div>'
        f'<div id="wrapper_{fid}"></div><div id="content_{fid}" class="forum_content"></div></div></div>'
    )


def thread(fid, text, replies=(), **kw):
    """``replies`` : liste de (fid, texte, sous-réponses)."""
    def sub(items):
        if not items:
            return ""
        lis = "".join(f"<li >{message(r[0], r[1], reply=True)}{sub(r[2] if len(r) > 2 else ())}</li>" for r in items)
        return f'<ul style="margin-left:20px;">{lis}</ul>'
    return f'<hr size="1" color="#e5e5e5"><li class="forum-fil">{message(fid, text, **kw)}{sub(replies)}</li>'


def page(article_id="900001", title="Titre\xa0: article fictif‎", forum_html=None, count=None,
         published="Publié le mardi 18 novembre 2025 à 23h15min",
         crumbs=(("1", "Actualités"), ("4", "Société")), chapo="Chapô fictif.",
         body="<p>Premier paragraphe.</p><div class=\"spip_document spip_documents\">Légende photo</div><p>Second   paragraphe.</p>"):
    crumb = '<div><a href="https://lefaso.net/">Accueil</a>' + "".join(
        f'>&gt;<a href="spip.php?rubrique{i}">{n}</a>' for i, n in crumbs) + "</div>"
    forum = ""
    if forum_html is not None:
        forum = f"<h2>Vos réactions ({count})</h2><ul id=\"navforum\" class=\"forum\">{forum_html}</ul>"
    chapo_html = f"<p>{chapo}</p>" if chapo else ""
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<link rel="canonical" href="https://lefaso.net/spip.php?article{article_id}"></head><body>
<h1 class="entry-title">Newsletter LeFaso.net</h1>
<div class="article_content">Chaque matin, recevez gratuitement l'actualité.</div>
<div class="row"><div class="col-xs-12">{crumb}<h1 class="entry-title">{title}</h1>
<div><p>{published}</p> PARTAGER :</div></div>
<div class="col-xs-12 col-md-8"><img src="x.jpg"><h3></h3>{chapo_html}
<div class="article_content">{body}</div></div></div>
{forum}</body></html>"""


def listing(rubric_id, article_ids, next_offsets=(), sidebar=("999",), subrubrics=(), counts=None):
    """Page de rubrique fictive : articles (compteur ``wr()``), encadré répété, pagination SPIP."""
    counts = counts or {}

    def item(a):
        wr = (f"<script type=\"text/javascript\">wr('{counts[a]}', 'spip.php?article{a}#forum');</script>"
              if a in counts else "")
        return (f'<div><a href="spip.php?article{a}"><img></a><h3><a href="spip.php?article{a}">Article {a}</a></h3>'
                f'{wr}<abbr class="published" title="2026-10-27T13:18:26Z">mardi 27 octobre 2026</abbr></div>')
    arts = "".join(item(a) for a in article_ids)
    side = "<div class=\"left_events\">" + "".join(
        f'<h4><a href="spip.php?article{a}">À la une</a></h4>' for a in sidebar) + "</div>"
    pages = "".join(f'<a href="spip.php?rubrique{rubric_id}&amp;debut_articles={o}#pagination_articles">{o}</a>'
                    for o in next_offsets)
    subs = "".join(f'<a href="spip.php?rubrique{s}">Sous-rubrique {s}</a>' for s in subrubrics)
    menu = '<a href="spip.php?rubrique2">Politique</a><a href="spip.php?rubrique4">Société</a>'
    return f"<html><body><nav>{menu}<a href=\"spip.php?article64819\">Contact</a></nav>{side}<div>{arts}</div>{subs}<ul class=\"pagination_page\">{pages}</ul></body></html>"


RSS = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0" xmlns:dc="http://purl.org/dc/elements/1.1/"><channel>
<item><title>A</title><link>https://lefaso.net/spip.php?article900010</link><dc:date>2026-10-24T12:25:40Z</dc:date></item>
<item><title>B</title><link>https://lefaso.net/spip.php?article900011</link><dc:date>pas une date</dc:date></item>
<item><title>C</title><link>https://lefaso.net/spip.php?page=autre</link></item>
</channel></rss>"""
