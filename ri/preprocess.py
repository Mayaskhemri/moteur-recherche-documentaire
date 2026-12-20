# Découpage en mots, stop list et stemming
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .porter import porter_stem


TOKEN_RE = re.compile(r"(?:[A-Za-z]\.){2,}|\d+(?:[.,]\d+)+|[A-Za-z0-9]+(?:'[A-Za-z]+)*")


@dataclass(frozen=True)
class Token:
    term: str
    start: int
    end: int
    pos: int


def tokenize(text: str) -> list[Token]:
    tokens = []
    # pos compte aussi les stop words : les positions restent fidèles au texte
    for pos, m in enumerate(TOKEN_RE.finditer(text)):
        word, start, end = m.group().lower(), m.start(), m.end()
        if word.endswith("'s"):
            word, end = word[:-2], end - 2
        elif word[0].isdigit():
            word = word.replace(",", "")
        else:
            word = word.replace(".", "").replace("'", "")
        if len(word) == 1 and word.isalpha():
            continue
        tokens.append(Token(word, start, end, pos))
    return tokens


# un mot par ligne -> ensemble de mots
def load_stopwords(path: str | Path) -> set[str]:
    with open(path, encoding="latin-1") as f:
        return {line.strip().lower() for line in f if line.strip()}


class Stemmer:
    def __init__(self, stem_file: str | Path | None = None):
        self.table: dict[str, str] = {}
        if stem_file:
            self._load(stem_file)
        self._cache: dict[str, str] = {}

    # stem.txt : « racine | mot1 mot2 ... » -> dictionnaire mot -> racine
    def _load(self, path: str | Path) -> None:
        with open(path, encoding="latin-1") as f:
            for line in f:
                if "|" not in line:
                    continue
                root, _, words = line.partition("|")
                root = root.strip().lower()
                if not root or root == "root":
                    continue
                self.table.setdefault(root, root)
                for w in words.split():
                    self.table.setdefault(w.lower(), root)

    # d'abord stem.txt, sinon Porter
    def stem(self, word: str) -> str:
        r = self._cache.get(word)
        if r is None:
            r = self.table.get(word)
            if r is None:
                r = porter_stem(word)
            self._cache[word] = r
        return r


class Analyzer:
    def __init__(self, stopwords: set[str], stemmer: Stemmer):
        self.stopwords = stopwords
        self.stemmer = stemmer

    # texte -> mots sans stop words, ramenés à leur racine
    def analyze(self, text: str) -> list[Token]:
        return [tok for _, tok in self.analyze_with_surface(text)]

    # pareil, mais on garde aussi le mot exact (pour les jokers)
    def analyze_with_surface(self, text: str) -> list[tuple[str, Token]]:
        return [
            (t.term, Token(self.stemmer.stem(t.term), t.start, t.end, t.pos))
            for t in tokenize(text)
            if t.term not in self.stopwords
        ]

    def normalize_term(self, word: str) -> str | None:
        word = word.lower()
        return None if word in self.stopwords else self.stemmer.stem(word)
