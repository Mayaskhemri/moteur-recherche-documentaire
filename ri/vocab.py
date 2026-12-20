# Jokers et fautes de frappe : index des bigrammes + distance d'édition
from __future__ import annotations

import re
from collections import Counter

K = 2


# « noriega » -> {$n, no, or, ri, ie, eg, ga, a$}
def kgrams(word: str, k: int = K) -> set[str]:
    padded = f"${word}$"
    return {padded[i:i + k] for i in range(len(padded) - k + 1)}


# distance d'édition (programmation dynamique)
def damerau_levenshtein(a: str, b: str, max_dist: int | None = None) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    prev2: list[int] = []
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1,
                         cur[j - 1] + 1,
                         prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if max_dist is not None and min(cur) > max_dist:
            return max_dist + 1
        prev2, prev = prev, cur
    return prev[lb]


# distance auto : 1 pour les mots courts, 2 sinon
def default_max_dist(word: str) -> int:
    n = len(word)
    return 0 if n < 3 else 1 if n <= 5 else 2


class Vocabulary:
    def __init__(self, surface: dict[str, str], surface_cf: dict[str, int]):
        self.surface = surface
        self.cf = surface_cf
        self.kgram_index: dict[str, set[str]] = {}
        for w in surface:
            for g in kgrams(w):
                self.kgram_index.setdefault(g, set()).add(w)

    # bigrammes du motif -> mots candidats -> vérification avec une regex
    def expand_wildcard(self, pattern: str, limit: int = 500) -> list[str]:
        pattern = pattern.lower()
        regex = re.compile("^" + ".*".join(map(re.escape, pattern.split("*"))) + "$")

        grams: set[str] = set()
        for piece in f"${pattern}$".split("*"):
            grams |= {piece[i:i + K] for i in range(len(piece) - K + 1)}
        if grams:
            lists = sorted((self.kgram_index.get(g, set()) for g in grams), key=len)
            candidates = set.intersection(*lists)
        else:
            candidates = set(self.surface)
        matches = [w for w in candidates if regex.match(w)]
        matches.sort(key=lambda w: (-self.cf.get(w, 0), w))
        return matches[:limit]

    # mots du vocabulaire à distance <= d du mot tapé
    def fuzzy_matches(self, word: str, max_dist: int | None = None) -> list[tuple[str, int]]:
        word = word.lower()
        d = default_max_dist(word) if max_dist is None else max_dist
        if d == 0:
            return [(word, 0)] if word in self.surface else []
        q_grams = kgrams(word)
        # une inversion de lettres change jusqu'à 3 bigrammes
        need = len(q_grams) - (K + 1) * d
        counts: Counter[str] = Counter()
        for g in q_grams:
            for w in self.kgram_index.get(g, ()):
                counts[w] += 1
        if need <= 0:
            candidates = (w for w in self.surface if abs(len(w) - len(word)) <= d)
        else:
            candidates = (w for w, c in counts.items() if c >= need)
        result = []
        for w in candidates:
            if abs(len(w) - len(word)) > d:
                continue
            dist = damerau_levenshtein(word, w, d)
            if dist <= d:
                result.append((w, dist))
        result.sort(key=lambda x: (x[1], -self.cf.get(x[0], 0), x[0]))
        return result

    def suggest(self, word: str) -> str | None:
        word = word.lower()
        if word in self.surface:
            return None
        matches = self.fuzzy_matches(word, max(1, default_max_dist(word)))
        return matches[0][0] if matches else None
