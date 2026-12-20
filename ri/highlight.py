# Surlignage des mots trouvés et choix de l'extrait
from __future__ import annotations

import html

from .preprocess import Analyzer, Token


# positions (début, fin) des mots à surligner dans le texte
def match_spans(content: str, analyzer: Analyzer, terms: set[str],
                phrases: list[list[tuple[str, int]]],
                words: set[str] = frozenset(),
                nears: list[tuple[str, str, int]] = ()) -> list[tuple[int, int]]:
    pairs = analyzer.analyze_with_surface(content)
    tokens = [t for _, t in pairs]
    spans = [(t.start, t.end) for w, t in pairs if t.term in terms or w in words]
    if phrases:
        by_pos: dict[int, Token] = {t.pos: t for t in tokens}
        for rel in phrases:
            for t in tokens:
                if t.term != rel[0][0]:
                    continue
                last = None
                for term, off in rel:
                    tok = by_pos.get(t.pos + off)
                    if tok is None or tok.term != term:
                        break
                    last = tok
                else:
                    spans.append((t.start, last.end))
    for a, b, k in nears:
        for ta in tokens:
            if ta.term != a:
                continue
            for tb in tokens:
                if tb.term == b and abs(ta.pos - tb.pos) <= k:
                    spans.append((min(ta.start, tb.start), max(ta.end, tb.end)))
    spans.sort()
    merged: list[tuple[int, int]] = []
    for s, e in spans:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


# entoure les mots trouvés de <mark>
def to_html(content: str, spans: list[tuple[int, int]], start: int = 0,
            end: int | None = None, mark_ids: bool = False) -> str:
    end = len(content) if end is None else end
    out, cur = [], start
    for i, (s, e) in enumerate(spans):
        if e <= start or s >= end:
            continue
        s, e = max(s, start), min(e, end)
        out.append(html.escape(content[cur:s]))
        attr = f' id="m{i}"' if mark_ids else ""
        out.append(f"<mark{attr}>{html.escape(content[s:e])}</mark>")
        cur = e
    out.append(html.escape(content[cur:end]))
    return "".join(out)


# extrait : la zone de 260 caractères qui contient le plus de mots trouvés
def snippet(content: str, spans: list[tuple[int, int]], width: int = 260) -> tuple[int, int]:
    if not spans:
        return 0, min(len(content), width)
    best, best_i = -1, 0
    j = 0
    for i, (s, _) in enumerate(spans):
        while j < len(spans) and spans[j][1] - s <= width:
            j += 1
        if j - i > best:
            best, best_i = j - i, i
    s0 = spans[best_i][0]
    start = max(0, s0 - width // 4)

    if start > 0:
        sp = content.find(" ", start)
        start = sp + 1 if 0 <= sp < s0 else start
    end = min(len(content), start + width)
    if end < len(content):
        sp = content.rfind(" ", start, end)
        end = sp if sp > s0 else end
    return start, end


def to_terminal(content: str, spans: list[tuple[int, int]], start: int, end: int) -> str:
    out, cur = [], start
    for s, e in spans:
        if e <= start or s >= end:
            continue
        s, e = max(s, start), min(e, end)
        out.append(content[cur:s])
        out.append(f"\033[1;33m{content[s:e]}\033[0m")
        cur = e
    out.append(content[cur:end])
    return "".join(out).replace("\n", " ")
