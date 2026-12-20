# Analyse de la requête : lexer + parseur récursif descendant (NOT > NEAR > AND > OR)
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union

from .preprocess import Analyzer


class QueryError(ValueError):
    """Requête mal formée (message destiné à l'utilisateur)."""


# nœuds de l'arbre de la requête
@dataclass(frozen=True)
class Term:
    term: str
    word: str = ""


@dataclass(frozen=True)
class Phrase:
    text: str


@dataclass(frozen=True)
class Wildcard:
    pattern: str


@dataclass(frozen=True)
class Fuzzy:
    word: str
    max_dist: int | None = None


@dataclass(frozen=True)
class Near:
    left: Term
    right: Term
    k: int = 5


@dataclass(frozen=True)
class And:
    children: tuple


@dataclass(frozen=True)
class Or:
    children: tuple


@dataclass(frozen=True)
class Not:
    child: object


Node = Union[Term, Phrase, Wildcard, Fuzzy, Near, And, Or, Not]


_LEX_RE = re.compile(r'"([^"]*)"|(\()|(\))|([^\s()"]+)')
_FUZZY_RE = re.compile(r"^(.+?)~(\d?)$")
_NEAR_RE = re.compile(r"^NEAR(?:/(\d+))?$")
DEFAULT_NEAR = 5


# découpe la requête en morceaux : mots, opérateurs, parenthèses, phrases
def lex(query: str) -> list[tuple[str, str]]:
    tokens = []
    for m in _LEX_RE.finditer(query):
        phrase, lp, rp, word = m.groups()
        if phrase is not None:
            tokens.append(("PHRASE", phrase))
        elif lp:
            tokens.append(("LP", "("))
        elif rp:
            tokens.append(("RP", ")"))
        elif word in ("AND", "OR", "NOT"):
            tokens.append((word, word))
        elif _NEAR_RE.match(word):
            k = _NEAR_RE.match(word).group(1)
            tokens.append(("NEAR", int(k) if k else DEFAULT_NEAR))
        else:
            tokens.append(("WORD", word))
    return tokens


def _combine(cls, items: list):
    items = [i for i in items if i is not None]
    if not items:
        return None
    return items[0] if len(items) == 1 else cls(tuple(items))


class _Parser:
    def __init__(self, tokens, analyzer: Analyzer, default_op: str):
        self.tokens, self.analyzer, self.default_op = tokens, analyzer, default_op
        self.i = 0

    def kind(self) -> str | None:
        return self.tokens[self.i][0] if self.i < len(self.tokens) else None

    def starts_primary(self) -> bool:
        return self.kind() in ("LP", "PHRASE", "WORD", "NOT")

    # OR (priorité la plus faible)
    def parse_expr(self):
        items = [self.parse_and()]
        while True:
            if self.kind() == "OR":
                self.i += 1
            elif self.default_op == "OR" and self.starts_primary():
                pass
            else:
                break
            items.append(self.parse_and())
        return _combine(Or, items)

    # AND, ou deux mots côte à côte (opérateur par défaut)
    def parse_and(self):
        items = [self.parse_near()]
        while True:
            if self.kind() == "AND":
                self.i += 1
            elif self.default_op == "AND" and self.starts_primary():
                pass
            else:
                break
            items.append(self.parse_near())
        return _combine(And, items)

    # NEAR/k entre deux mots
    def parse_near(self):
        left = self.parse_unary()
        while self.kind() == "NEAR":
            k = self.tokens[self.i][1]
            self.i += 1
            right = self.parse_unary()
            if not isinstance(left, Term) or not isinstance(right, Term):
                raise QueryError("NEAR relie deux mots simples (ni stop word, ni joker, ni phrase)")
            left = Near(left, right, k)
        return left

    # NOT
    def parse_unary(self):
        if self.kind() == "NOT":
            self.i += 1
            child = self.parse_unary()
            return Not(child) if child is not None else None
        return self.parse_primary()

    # un mot, une phrase, un joker, un mot~ ou une parenthèse
    def parse_primary(self):
        kind = self.kind()
        if kind is None:
            raise QueryError("Requête incomplète : un terme est attendu à la fin")
        if kind == "LP":
            self.i += 1
            node = self.parse_expr()
            if self.kind() != "RP":
                raise QueryError("Parenthèse fermante manquante")
            self.i += 1
            return node
        value = self.tokens[self.i][1]
        if kind == "PHRASE":
            self.i += 1
            return self._from_text(value)
        if kind == "WORD":
            self.i += 1
            if "*" in value:
                return Wildcard(value.lower())
            m = _FUZZY_RE.match(value)
            if m:
                return Fuzzy(m.group(1).lower(), int(m.group(2)) if m.group(2) else None)
            return self._from_text(value)
        raise QueryError(f"Opérateur « {value if kind != 'NEAR' else 'NEAR'} » inattendu (il manque un terme avant)")

    def _from_text(self, text: str):
        pairs = self.analyzer.analyze_with_surface(text)
        if not pairs:
            return None
        if len(pairs) == 1:
            word, tok = pairs[0]
            return Term(tok.term, word)
        return Phrase(text)


# point d'entrée : texte de la requête -> arbre
def parse(query: str, analyzer: Analyzer, default_op: str = "AND") -> Node | None:
    if default_op not in ("AND", "OR"):
        raise ValueError("default_op doit valoir 'AND' ou 'OR'")
    parser = _Parser(lex(query), analyzer, default_op)
    node = parser.parse_expr()
    if parser.i < len(parser.tokens):
        raise QueryError("Parenthèse fermante inattendue")
    return node
