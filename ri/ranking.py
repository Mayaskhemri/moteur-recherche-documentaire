# Classement : cosinus entre les vecteurs tf-idf du document et de la requête
from __future__ import annotations

import math

from .index import InvertedIndex


class Ranker:
    def __init__(self, index: InvertedIndex):
        self.index = index

        # normes des documents, calculées une seule fois au démarrage
        norm2 = [0.0] * index.n_docs
        for term, plist in index.postings.items():
            idf = index.idf(term)
            for d, positions in plist.items():
                w = (1 + math.log10(len(positions))) * idf
                norm2[d] += w * w
        self.norm = [math.sqrt(x) for x in norm2]

    # score cosinus de chaque document candidat
    def score(self, query_terms: dict[str, float], candidates: set[int]) -> dict[int, float]:
        idx = self.index
        qw = {t: (1 + math.log10(q)) * idx.idf(t) for t, q in query_terms.items() if idx.df(t)}
        qnorm = math.sqrt(sum(w * w for w in qw.values())) or 1.0
        scores = dict.fromkeys(candidates, 0.0)
        for t, wq in qw.items():
            idf = idx.idf(t)
            for d, pos in idx.postings_of(t).items():
                if d in scores:
                    scores[d] += (1 + math.log10(len(pos))) * idf * wq
        for d in scores:
            scores[d] /= (self.norm[d] or 1.0) * qnorm
        return scores
