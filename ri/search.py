# Évaluation de la requête (ensembles de documents), puis classement tf-idf
from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from .index import InvertedIndex
from .preprocess import Analyzer
from .query import And, Fuzzy, Near, Node, Not, Or, Phrase, Term, Wildcard, parse
from .ranking import Ranker
from .vocab import Vocabulary, default_max_dist


@dataclass
class Expansion:
    source: str
    words: list[str]


@dataclass
class SearchResult:
    query: str
    hits: list[tuple[int, float]] = field(default_factory=list)
    expansions: list[Expansion] = field(default_factory=list)
    suggestions: dict[str, str] = field(default_factory=dict)
    corrected_query: str | None = None

    highlight_terms: set[str] = field(default_factory=set)
    highlight_words: set[str] = field(default_factory=set)
    phrases: list[list[tuple[str, int]]] = field(default_factory=list)
    nears: list[tuple[str, str, int]] = field(default_factory=list)
    query_terms: dict[str, float] = field(default_factory=dict)
    elapsed_ms: float = 0.0

    @property
    def doc_ids(self) -> list[int]:
        return [d for d, _ in self.hits]


class _Context:
    def __init__(self) -> None:
        self.expansions: dict[object, Expansion] = {}
        self.unknown: list[str] = []


class Searcher:
    def __init__(self, index: InvertedIndex, analyzer: Analyzer):
        self.index = index
        self.analyzer = analyzer
        self._vocab: Vocabulary | None = None
        self._ranker: Ranker | None = None

    @property
    def vocab(self) -> Vocabulary:
        if self._vocab is None:
            self._vocab = Vocabulary(self.index.surface, self.index.surface_cf)
        return self._vocab

    @property
    def ranker(self) -> Ranker:
        if self._ranker is None:
            self._ranker = Ranker(self.index)
        return self._ranker

    def search(self, query: str, default_op: str = "AND") -> list[int]:
        return self.run(query, default_op).doc_ids

    # lance la requête : sélection des documents, puis classement
    def run(self, query: str, default_op: str = "AND") -> SearchResult:
        t0 = time.perf_counter()
        res = SearchResult(query=query)
        node = parse(query, self.analyzer, default_op)
        if node is not None:
            ctx = _Context()
            docs = self.evaluate(node, ctx)
            res.expansions = list(ctx.expansions.values())
            self._suggest(ctx, res)
            self._collect_highlights(node, ctx, res, negated=False)
            scores = self.ranker.score(res.query_terms, docs)
            res.hits = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        res.elapsed_ms = (time.perf_counter() - t0) * 1000
        return res

    # « Vouliez-vous dire » pour les mots inconnus
    def _suggest(self, ctx: _Context, res: SearchResult) -> None:
        for word in dict.fromkeys(ctx.unknown):
            sugg = self.vocab.suggest(word)
            if sugg:
                res.suggestions[word] = sugg
        corrected = res.query
        for w, s in res.suggestions.items():
            corrected = re.sub(rf"(?i)(?<![\w*~]){re.escape(w)}(?![\w*~])", s, corrected)
        res.corrected_query = corrected if corrected != res.query else None

    def evaluate(self, node: Node, ctx: _Context | None = None) -> set[int]:
        ctx = ctx or _Context()
        if isinstance(node, Term):
            if self.index.df(node.term) == 0:
                ctx.unknown.append(node.word)
            return self.index.docs_with(node.term)
        if isinstance(node, Phrase):
            return self._phrase(node.text)
        # AND = intersection, OR = union, NOT = complémentaire
        if isinstance(node, And):
            sets = sorted((self.evaluate(c, ctx) for c in node.children), key=len)
            return set.intersection(*sets)
        if isinstance(node, Or):
            return set().union(*(self.evaluate(c, ctx) for c in node.children))
        if isinstance(node, Not):
            return set(range(self.index.n_docs)) - self.evaluate(node.child, ctx)
        if isinstance(node, Near):
            return self._near(node)
        if isinstance(node, Wildcard):
            return self._wildcard(node, ctx)
        if isinstance(node, Fuzzy):
            return self._fuzzy(node, ctx)
        raise TypeError(f"Nœud inconnu : {node!r}")

    # NEAR : les deux listes de positions (triées) sont parcourues ensemble
    def _near(self, node: Near) -> set[int]:
        a, b = node.left.term, node.right.term
        found = set()
        for d in self.index.docs_with(a) & self.index.docs_with(b):
            pa, pb = self.index.postings_of(a)[d], self.index.postings_of(b)[d]
            i = j = 0
            while i < len(pa) and j < len(pb):
                if abs(pa[i] - pb[j]) <= node.k:
                    found.add(d)
                    break
                if pa[i] < pb[j]:
                    i += 1
                else:
                    j += 1
        return found

    def _docs_with_words(self, words: list[str]) -> set[int]:
        docs: set[int] = set()
        for w in words:
            docs.update(self.index.surface_docs.get(w, ()))
        return docs

    # joker : on remplace par un OR des mots qui correspondent
    def _wildcard(self, node: Wildcard, ctx: _Context) -> set[int]:
        if node not in ctx.expansions:
            ctx.expansions[node] = Expansion(node.pattern, self.vocab.expand_wildcard(node.pattern))
        return self._docs_with_words(ctx.expansions[node].words)

    # mot~ : on remplace par un OR des mots proches
    def _fuzzy(self, node: Fuzzy, ctx: _Context) -> set[int]:
        if node not in ctx.expansions:
            d = node.max_dist if node.max_dist is not None else max(1, default_max_dist(node.word))
            words = [w for w, _ in self.vocab.fuzzy_matches(node.word, d)]
            ctx.expansions[node] = Expansion(f"{node.word}~{d}", words)
        return self._docs_with_words(ctx.expansions[node].words)

    # liste des mots à surligner (sauf ceux sous un NOT)
    def _collect_highlights(self, node, ctx: _Context, res: SearchResult, negated: bool) -> None:
        if isinstance(node, Not):
            self._collect_highlights(node.child, ctx, res, not negated)
        elif isinstance(node, (And, Or)):
            for c in node.children:
                self._collect_highlights(c, ctx, res, negated)
        elif negated:
            return
        elif isinstance(node, Term):
            res.highlight_terms.add(node.term)
            self._add_terms(res, [node.term])
        elif isinstance(node, Near):
            res.nears.append((node.left.term, node.right.term, node.k))
            self._add_terms(res, [node.left.term, node.right.term])
        elif isinstance(node, Phrase):
            toks = self.analyzer.analyze(node.text)
            res.phrases.append([(t.term, t.pos - toks[0].pos) for t in toks])
            self._add_terms(res, [t.term for t in toks])
        elif isinstance(node, (Wildcard, Fuzzy)):
            words = ctx.expansions[node].words
            res.highlight_words.update(words)

            self._add_terms(res, list(dict.fromkeys(self.vocab.surface[w] for w in words)))

    @staticmethod
    def _add_terms(res: SearchResult, terms: list[str]) -> None:
        for t in terms:
            res.query_terms[t] = res.query_terms.get(t, 0.0) + 1.0

    # phrase : les mots doivent être à des positions qui se suivent
    def _phrase(self, text: str) -> set[int]:
        tokens = self.analyzer.analyze(text)
        if not tokens:
            return set()
        base = tokens[0].pos
        rel = [(t.term, t.pos - base) for t in tokens]
        candidates = set.intersection(*(self.index.docs_with(term) for term, _ in rel))
        found = set()
        for doc_id in candidates:
            first = self.index.postings_of(rel[0][0])[doc_id]
            others = [(set(self.index.postings_of(term)[doc_id]), off) for term, off in rel[1:]]
            if any(all(p + off in positions for positions, off in others) for p in first):
                found.add(doc_id)
        return found
