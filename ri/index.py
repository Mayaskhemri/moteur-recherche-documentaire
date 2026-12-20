# Index inversé : terme -> {doc_id -> [positions]}
from __future__ import annotations

import math
import pickle
from pathlib import Path
from typing import Iterable

from .loader import Document
from .preprocess import Analyzer

FORMAT_VERSION = 2


class InvertedIndex:
    def __init__(self) -> None:
        self.postings: dict[str, dict[int, list[int]]] = {}
        self.docnos: list[str] = []
        self.titles: list[str] = []
        self.contents: list[str] = []
        self.doc_len: list[int] = []
        self.surface: dict[str, str] = {}
        self.surface_cf: dict[str, int] = {}
        self.surface_docs: dict[str, list[int]] = {}
        self._id_of: dict[str, int] = {}

    # ajoute une dépêche à l'index et renvoie son numéro
    def add_document(self, doc: Document, analyzer: Analyzer) -> int:
        doc_id = len(self.docnos)
        pairs = analyzer.analyze_with_surface(doc.content)
        tokens = [t for _, t in pairs]
        for word, t in pairs:
            # on range la position du mot : terme -> document -> positions
            self.postings.setdefault(t.term, {}).setdefault(doc_id, []).append(t.pos)
            self.surface[word] = t.term
            self.surface_cf[word] = self.surface_cf.get(word, 0) + 1
            docs = self.surface_docs.setdefault(word, [])
            if not docs or docs[-1] != doc_id:
                docs.append(doc_id)
        self.docnos.append(doc.docno)
        self.titles.append(doc.title)
        self.contents.append(doc.content)
        self.doc_len.append(len(tokens))
        self._id_of[doc.docno] = doc_id
        return doc_id

    # construit l'index à partir de toutes les dépêches
    @classmethod
    def build(cls, docs: Iterable[Document], analyzer: Analyzer) -> "InvertedIndex":
        index = cls()
        for doc in docs:
            index.add_document(doc, analyzer)
        return index

    @property
    def n_docs(self) -> int:
        return len(self.docnos)

    def vocabulary(self) -> list[str]:
        return sorted(self.postings)

    def display_title(self, doc_id: int, width: int = 90) -> str:
        if self.titles[doc_id]:
            return self.titles[doc_id]
        first = self.contents[doc_id].split("\n", 1)[0]
        return first if len(first) <= width else first[:width].rsplit(" ", 1)[0] + " …"

    def doc_id(self, docno: str) -> int:
        return self._id_of[docno]

    def postings_of(self, term: str) -> dict[int, list[int]]:
        return self.postings.get(term, {})

    # documents qui contiennent le terme
    def docs_with(self, term: str) -> set[int]:
        return set(self.postings.get(term, ()))

    # df = nombre de documents qui contiennent le terme
    def df(self, term: str) -> int:
        return len(self.postings.get(term, ()))

    # tf = nombre d'apparitions du terme dans le document
    def tf(self, term: str, doc_id: int) -> int:
        return len(self.postings.get(term, {}).get(doc_id, ()))

    # idf = log10(N / df)
    def idf(self, term: str) -> float:
        df = self.df(term)
        return math.log10(self.n_docs / df) if df else 0.0

    def stats(self) -> dict[str, float]:
        return {
            "documents": self.n_docs,
            "termes distincts": len(self.postings),
            "mots de surface": len(self.surface),
            "couples (terme, doc)": sum(len(p) for p in self.postings.values()),
            "tokens indexés": sum(self.doc_len),
            "longueur moyenne": sum(self.doc_len) / max(self.n_docs, 1),
        }

    # sauvegarde l'index dans index.pkl
    def save(self, path: str | Path) -> None:
        data = {
            "version": FORMAT_VERSION,
            "postings": self.postings,
            "docnos": self.docnos,
            "titles": self.titles,
            "contents": self.contents,
            "doc_len": self.doc_len,
            "surface": self.surface,
            "surface_cf": self.surface_cf,
            "surface_docs": self.surface_docs,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "InvertedIndex":
        with open(path, "rb") as f:
            data = pickle.load(f)
        if data.get("version") != FORMAT_VERSION:
            raise ValueError("Format d'index incompatible : reconstruire avec build_index.py")
        index = cls()
        index.postings = data["postings"]
        index.docnos = data["docnos"]
        index.titles = data["titles"]
        index.contents = data["contents"]
        index.doc_len = data["doc_len"]
        index.surface = data["surface"]
        index.surface_cf = data["surface_cf"]
        index.surface_docs = data["surface_docs"]
        index._id_of = {d: i for i, d in enumerate(index.docnos)}
        return index
