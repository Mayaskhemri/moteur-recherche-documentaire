# Lecture des fichiers AP et découpage en documents
from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

DOC_RE = re.compile(r"<DOC>(.*?)</DOC>", re.S)
FIELD_RE = re.compile(r"<(\w+)>(.*?)</\1>", re.S)
DAY_FILE_RE = re.compile(r"^AP\d{6}(\.Z)?$")


ENTITIES = {"amp": "&", "lsqb": "[", "rsqb": "]", "plus": "+", "equals": "="}
ENTITY_RE = re.compile(r"&(amp|lsqb|rsqb|plus|equals);?")


NOTE_HEAD_RE = re.compile(
    r"^(Eds?\b|Editors?\b|LaserPhoto|AP Photos?|\$?adv\s*\d*\b|For Release|URGENT\b|BULLETIN\b|"
    r"With (AM|PM|BC)?-?|WASHN:|Repeat|Corrected|Correction|Embargoed|Moved)", re.I)


@dataclass
class Document:
    docno: str
    title: str
    text: str
    dateline: str = ""
    byline: str = ""

    @property
    def content(self) -> str:
        return f"{self.title}\n\n{self.text}" if self.title else self.text


# lit un fichier du corpus (compressé ou non)
def read_day_file(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix == ".Z":
        try:
            data = subprocess.run(
                ["gzip", "-dc", str(path)], check=True, capture_output=True
            ).stdout
        except (FileNotFoundError, subprocess.CalledProcessError):
            try:
                import unlzw3
                data = unlzw3.unlzw(data)
            except ImportError as exc:
                raise RuntimeError(
                    f"Impossible de décompresser {path} : installer gzip ou `pip install unlzw3`"
                ) from exc
    return data.decode("latin-1")


def find_day_files(ap_dir: str | Path) -> list[Path]:
    ap_dir = Path(ap_dir)
    return sorted(
        p for p in ap_dir.rglob("*") if p.is_file() and DAY_FILE_RE.match(p.name)
    )


def _clean(s: str) -> str:
    s = ENTITY_RE.sub(lambda m: ENTITIES[m.group(1)], s)
    s = s.replace("``", '"').replace("''", '"')
    return re.sub(r"[ \t]+", " ", s).strip()


# extrait le numéro, le titre et le texte d'une dépêche
def parse_doc(block: str) -> Document | None:
    fields: dict[str, list[str]] = {}
    for tag, value in FIELD_RE.findall(block):
        fields.setdefault(tag.upper(), []).append(value)
    if "DOCNO" not in fields:
        return None
    heads = [_clean(h).replace("\n", " ") for h in fields.get("HEAD", []) if _clean(h)]

    title = next((h for h in heads if not NOTE_HEAD_RE.match(h)), "")

    paras: list[str] = []
    for raw in "\n".join(fields.get("TEXT", [""])).splitlines():
        line = _clean(raw)
        if not line:
            continue
        if raw[:1] in (" ", "\t") or not paras:
            paras.append(line)
        else:
            paras[-1] += " " + line
    text = "\n".join(paras)
    return Document(
        docno=fields["DOCNO"][0].strip(),
        title=title,
        text=text.strip(),
        dateline=_clean(" ".join(fields.get("DATELINE", []))),
        byline=_clean(" ".join(fields.get("BYLINE", []))),
    )


# renvoie les dépêches une par une, sans doublons
def iter_documents(ap_dir: str | Path) -> Iterator[Document]:
    seen: set[str] = set()
    for path in find_day_files(ap_dir):
        for block in DOC_RE.findall(read_day_file(path)):
            doc = parse_doc(block)
            if doc and doc.docno not in seen:
                seen.add(doc.docno)
                yield doc


def load_corpus(ap_dir: str | Path) -> dict[str, Document]:
    return {d.docno: d for d in iter_documents(ap_dir)}
