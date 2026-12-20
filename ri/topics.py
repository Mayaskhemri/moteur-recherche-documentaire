# Transforme les questions de queries.txt en requêtes
from __future__ import annotations

import re
from pathlib import Path

META_WORDS = {
    "document", "documents", "will", "must", "discuss", "discusses", "report", "reports",
    "identify", "identifies", "describe", "describes", "cite", "include", "includes",
    "predict", "anticipate", "either", "one", "both", "any", "some", "certain", "type",
    "something", "instances", "actual", "actually", "even", "specified", "existing",
    "pending", "current", "ongoing", "event", "result", "development", "efforts",
    "role", "making", "way", "sides", "contrasted", "basis", "solely", "location",
    "least", "directly", "caused", "doing", "since", "used", "use", "against",
}

_LINE_RE = re.compile(r"^\s*(\d+)\.\s*(.+?)\s*$")


# lit queries.txt -> liste (numéro, question)
def load_topics(path: str | Path) -> list[tuple[str, str]]:
    topics = []
    with open(path, encoding="latin-1") as f:
        for line in f:
            m = _LINE_RE.match(line)
            if m:
                topics.append((m.group(1), re.sub(r"\s+", " ", m.group(2))))
    return topics


# enlève les mots inutiles et les parenthèses de la question
def topic_to_query(text: str) -> str:
    text = text.replace("(", " ").replace(")", " ")
    out = []
    for piece in re.findall(r'"[^"]*"|\S+', text):
        if piece.startswith('"'):
            out.append(piece)
            continue
        word = piece.strip(",;:!?")
        if not re.fullmatch(r"(?:[A-Za-z]\.){2,}", word):
            word = word.rstrip(".")
        if not word or word.lower() in META_WORDS:
            continue
        if word in ("AND", "OR", "NOT"):
            word = word.lower()
        out.append(word)
    return " ".join(out)
