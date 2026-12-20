# Interface web : python3 app.py index.pkl stopwords.txt stem.txt queries.txt, puis http://localhost:8000
from __future__ import annotations

import html
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlencode, urlparse

from ri.highlight import match_spans, snippet, to_html
from ri.index import InvertedIndex
from ri.preprocess import Analyzer, Stemmer, load_stopwords
from ri.query import QueryError
from ri.search import Searcher
from ri.topics import load_topics, topic_to_query

PER_PAGE = 10
SEARCHER: Searcher
TOPICS: list[tuple[str, str]] = []

CSS = """
:root { --ink:#1f2a2e; --muted:#5f6b6d; --line:#dfe5e2; --accent:#0f766e; --bg:#f3f5f2;
        --mark:#fde68a; --serif:Georgia,"DejaVu Serif","Times New Roman",serif; }
* { box-sizing:border-box; }
a { color:var(--accent); }
body { margin:0; font:15px/1.6 "Trebuchet MS","Segoe UI","DejaVu Sans",Arial,sans-serif; color:var(--ink);
       background:var(--bg); }
header { background:var(--accent); padding:16px 24px; }
header .top { display:flex; align-items:baseline; gap:18px; max-width:980px; margin:auto; }
header h1 { font:600 21px var(--serif); margin:0; } header h1 a { color:#fff; text-decoration:none; }
header nav a { color:#d5ece8; margin-right:14px; font-size:14px; } header nav a:hover { color:#fff; }
main { max-width:980px; margin:20px auto; padding:0 24px; }
form.search { background:#fff; border:1px solid var(--line); border-radius:10px; padding:16px; }
.qrow { display:flex; gap:8px; }
.qrow input[type=text] { flex:1; font:16px "DejaVu Sans Mono",Consolas,Menlo,monospace; padding:10px 12px;
       border:1px solid #b9c7c3; border-radius:8px; }
.qrow input[type=text]:focus { outline:2px solid var(--accent); outline-offset:-1px; }
button { background:var(--accent); color:#fff; border:0; border-radius:8px; padding:0 20px;
         font:600 15px inherit; font-family:inherit; cursor:pointer; }
button:hover { background:#115e59; }
.opts { display:flex; flex-wrap:wrap; gap:18px; margin-top:12px; font-size:14px; color:var(--muted); }
.opts select { font-size:14px; padding:3px; }
details.help { margin-top:10px; font-size:13.5px; color:var(--muted); }
details.help code { background:#e6efec; padding:1px 5px; border-radius:4px; color:var(--ink); }
details.help table td { padding:2px 12px 2px 0; vertical-align:top; }
.info { margin:16px 0 6px; color:var(--muted); font-size:14px; }
.notice { background:#fff; border:1px solid var(--line); border-left:3px solid var(--accent);
          padding:8px 12px; margin:8px 0; font-size:14px; border-radius:6px; }
.notice.warn { border-left-color:#d92d20; }
.notice b { font-family:ui-monospace,Menlo,monospace; }
ol.results { list-style:none; padding:0; margin:0; }
ol.results li { background:#fff; border:1px solid var(--line); border-radius:10px; padding:12px 16px;
                margin:10px 0; }
.rhead { display:flex; justify-content:space-between; gap:12px; }
.rhead a { font:600 17px var(--serif); color:var(--accent); text-decoration:none; }
.rhead a:hover { text-decoration:underline; }
.meta { color:var(--muted); font-size:12.5px; white-space:nowrap; font-variant-numeric:tabular-nums; }
.snip { margin-top:4px; color:#344054; }
mark { background:var(--mark); padding:0 1px; border-radius:2px; }
mark.cur { background:#fb923c; }
.pager { display:flex; gap:6px; flex-wrap:wrap; margin:18px 0 40px; }
.pager a, .pager span { padding:4px 10px; border:1px solid var(--line); border-radius:6px; background:#fff;
         text-decoration:none; color:var(--ink); font-size:14px; }
.pager span.cur { background:var(--accent); color:#fff; border-color:var(--accent); }
article { background:#fff; border:1px solid var(--line); border-radius:10px; padding:20px 28px; }
article h2 { margin:0 0 4px; font:600 24px var(--serif); color:var(--accent); }
article .body { white-space:pre-line; font:16px/1.7 Georgia,serif; margin-top:14px; }
.docbar { position:sticky; top:0; background:var(--bg); padding:10px 0; display:flex; gap:10px;
          align-items:center; font-size:14px; color:var(--muted); z-index:2; }
.docbar button { padding:5px 12px; font-size:14px; }
table.topics { border-collapse:collapse; background:#fff; width:100%; }
table.topics td { border-bottom:1px solid var(--line); padding:8px 10px; vertical-align:top; font-size:14px; }
table.topics code { font-size:12.5px; color:var(--muted); }
"""


def page(title: str, body: str) -> bytes:
    return f"""<!DOCTYPE html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head><body>
<header><div class="top"><h1><a href="/">Recherche documentaire · AP 1989</a></h1>
<nav><a href="/">Recherche</a><a href="/questions">Questions du corpus</a></nav></div></header>
<main>{body}</main></body></html>""".encode("utf-8")


# lit les paramètres de l'adresse (q, op, page)
def params_of(qs: dict) -> dict:
    get = lambda k, d: qs.get(k, [d])[0]
    return {
        "q": get("q", "").strip(),
        "op": "OR" if get("op", "AND") == "OR" else "AND",
        "p": max(1, int(get("p", "1")) if get("p", "1").isdigit() else 1),
    }


def link(path: str, prm: dict, **over) -> str:
    d = {"q": prm["q"], "op": prm["op"], "p": prm["p"]}
    d.update(over)
    return f"{path}?{urlencode(d)}"


# formulaire de recherche avec le choix AND / OR
def form_html(prm: dict) -> str:
    opt = lambda v, label, cur: f'<option value="{v}"{" selected" if v == cur else ""}>{label}</option>'
    return f"""<form class="search" method="get" action="/">
<div class="qrow"><input type="text" name="q" value="{html.escape(prm['q'])}" autofocus
 placeholder='ex. "military coup" AND (attempt* OR fail*) NOT panama'>
<button type="submit">Rechercher</button></div>
<div class="opts">
<label>Mots juxtaposés : <select name="op">{opt("AND", "AND (tous)", prm["op"])}{opt("OR", "OR (au moins un)", prm["op"])}</select></label>
</div></form>"""


# page des résultats
def search_page(prm: dict) -> bytes:
    body = form_html(prm)
    if not prm["q"]:
        idx = SEARCHER.index
        body += (f'<p class="info">{idx.n_docs:,} dépêches AP (16-31 décembre 1989), '
                 f'{len(idx.postings):,} termes indexés.</p>').replace(",", " ")
        return page("Recherche documentaire", body)
    try:
        res = SEARCHER.run(prm["q"], prm["op"])
    except QueryError as e:
        return page("Erreur", body + f'<div class="notice warn">Requête invalide : {html.escape(str(e))}</div>')

    for e in res.expansions:
        words = ", ".join(html.escape(w) for w in e.words[:20]) or "<i>aucun mot du corpus</i>"
        more = f" … (+{len(e.words) - 20})" if len(e.words) > 20 else ""
        body += f'<div class="notice"><b>{html.escape(e.source)}</b> → {words}{more}</div>'
    if res.corrected_query:
        unknown = ", ".join("« " + html.escape(w) + " »" for w in res.suggestions)
        body += (f'<div class="notice warn">Aucun document ne contient {unknown}. '
                 f'Vouliez-vous dire <a href="{html.escape(link("/", prm, q=res.corrected_query, p=1))}">'
                 f'<b>{html.escape(res.corrected_query)}</b></a> ?</div>')

    n = len(res.doc_ids)
    pages = max(1, (n + PER_PAGE - 1) // PER_PAGE)
    p = min(prm["p"], pages)
    body += (f'<p class="info">{n} document{"s" if n > 1 else ""} '
             f'· {res.elapsed_ms:.0f} ms · classés par similarité tf-idf</p><ol class="results">')
    idx = SEARCHER.index
    for rank, (d, score) in enumerate(res.hits[(p - 1) * PER_PAGE: p * PER_PAGE], (p - 1) * PER_PAGE + 1):
        content = idx.contents[d]
        spans = match_spans(content, SEARCHER.analyzer, res.highlight_terms, res.phrases,
                            res.highlight_words, res.nears)
        a, b = snippet(content, spans)
        snip = ("… " if a > 0 else "") + to_html(content, spans, a, b).replace("\n", " ") \
            + (" …" if b < len(content) else "")
        title = idx.display_title(d)
        href = html.escape(link(f"/doc/{quote(idx.docnos[d])}", prm))
        body += (f'<li><div class="rhead"><a href="{href}">{rank}. {html.escape(title)}</a>'
                 f'<span class="meta">score {score:.3f} · {len(spans)} occ. · {idx.docnos[d]}</span></div>'
                 f'<div class="snip">{snip}</div></li>')
    body += "</ol>"
    if pages > 1:
        body += '<div class="pager">'
        for i in range(1, pages + 1):
            if i == p:
                body += f'<span class="cur">{i}</span>'
            elif i <= 2 or i > pages - 2 or abs(i - p) <= 2:
                body += f'<a href="{html.escape(link("/", prm, p=i))}">{i}</a>'
            elif abs(i - p) == 3:
                body += "<span>…</span>"
        body += "</div>"
    return page(f"{prm['q']} — Recherche", body)


DOC_JS = """
<script>
const marks=[...document.querySelectorAll('article mark')]; let cur=-1;
const pos=document.getElementById('pos');
function go(step){ if(!marks.length) return; if(cur>=0) marks[cur].classList.remove('cur');
  cur=(cur+step+marks.length)%marks.length; marks[cur].classList.add('cur');
  marks[cur].scrollIntoView({block:'center',behavior:'smooth'}); pos.textContent=(cur+1)+' / '+marks.length; }
document.addEventListener('keydown',e=>{ if(e.key==='n') go(1); if(e.key==='p') go(-1); });
if(marks.length) go(1);
</script>"""


# page d'une dépêche complète, mots surlignés
def doc_page(docno: str, prm: dict) -> bytes:
    idx = SEARCHER.index
    try:
        d = idx.doc_id(docno)
    except KeyError:
        return page("Introuvable", f'<div class="notice warn">Document {html.escape(docno)} introuvable.</div>')
    content = idx.contents[d]
    spans: list = []
    if prm["q"]:
        try:
            res = SEARCHER.run(prm["q"], prm["op"])
            spans = match_spans(content, SEARCHER.analyzer, res.highlight_terms, res.phrases,
                                res.highlight_words, res.nears)
        except QueryError:
            pass
    title = idx.display_title(d)
    text = content[len(idx.titles[d]):].lstrip("\n") if idx.titles[d] else content
    offset = len(content) - len(text)
    title_html = (to_html(content, spans, 0, len(idx.titles[d])) if idx.titles[d]
                  else f'<span style="color:var(--muted)">(sans titre)</span>')
    back = html.escape(link("/", prm))
    body = (f'<div class="docbar"><a href="{back}">← résultats</a>'
            f'<span style="flex:1"></span>'
            f'<span>{len(spans)} passage(s) surligné(s)</span>'
            f'<button onclick="go(-1)" title="touche p">◀</button><span id="pos">–</span>'
            f'<button onclick="go(1)" title="touche n">▶</button></div>'
            f'<article><h2>{title_html}</h2><div class="meta">{docno} · {idx.doc_len[d]} termes indexés'
            f'{" · requête : " + html.escape(prm["q"]) if prm["q"] else ""}</div>'
            f'<div class="body">{to_html(content, spans, offset, len(content))}</div></article>{DOC_JS}')
    return page(title, body)


# page des 25 questions
def topics_page() -> bytes:
    if not TOPICS:
        return page("Questions", '<div class="notice">Aucun fichier de questions chargé.</div>')
    rows = ""
    for num, text in TOPICS:
        q = topic_to_query(text)
        href = html.escape("/?" + urlencode({"q": q, "op": "OR"}))
        rows += (f'<tr><td><b>{num}</b></td><td><a href="{href}">{html.escape(text)}</a><br>'
                 f'<code>{html.escape(q)}</code></td></tr>')
    body = ('<p class="info">Questions du corpus (queries.txt). Un clic lance la requête dérivée '
            '(mots « méta » retirés, mots reliés par OR, classement tf-idf).</p>'
            f'<table class="topics">{rows}</table>')
    return page("Questions du corpus", body)


# choisit la page à afficher selon l'adresse
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        prm = params_of(parse_qs(url.query))
        if url.path == "/":
            out, status = search_page(prm), 200
        elif url.path.startswith("/doc/"):
            out, status = doc_page(url.path[5:], prm), 200
        elif url.path == "/questions":
            out, status = topics_page(), 200
        else:
            out, status = page("404", '<div class="notice warn">Page introuvable.</div>'), 404
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, fmt, *args):
        sys.stderr.write(f"  {self.command} {self.path}\n")


def main(argv: list[str]) -> None:
    global SEARCHER, TOPICS
    port = next((int(a.split("=", 1)[1]) for a in argv if a.startswith("--port=")), 8000)
    args = [a for a in argv if not a.startswith("--")]
    if len(args) < 3:
        sys.exit(__doc__)
    print("Chargement de l'index…")
    index = InvertedIndex.load(args[0])
    SEARCHER = Searcher(index, Analyzer(load_stopwords(args[1]), Stemmer(args[2])))
    SEARCHER.vocab, SEARCHER.ranker
    if len(args) > 3:
        TOPICS = load_topics(args[3])
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Interface prête : http://localhost:{port}   (Ctrl+C pour arrêter)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main(sys.argv[1:])
