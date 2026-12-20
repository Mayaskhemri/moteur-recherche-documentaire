# Phase 1 : construit l'index à partir du corpus et le sauvegarde dans index.pkl
import os
import sys
import time

from ri.index import InvertedIndex
from ri.loader import iter_documents
from ri.preprocess import Analyzer, Stemmer, load_stopwords


def main(ap_dir, stop_file, stem_file, out_file, *terms):
    analyzer = Analyzer(load_stopwords(stop_file), Stemmer(stem_file))
    t0 = time.time()
    index = InvertedIndex.build(iter_documents(ap_dir), analyzer)
    print(f"Index construit en {time.time() - t0:.1f} s")
    for name, value in index.stats().items():
        print(f"  {name:<22} {value:,.1f}" if isinstance(value, float) else f"  {name:<22} {value:,}")
    index.save(out_file)
    print(f"Sauvegardé : {out_file} ({os.path.getsize(out_file) / 1e6:.1f} Mo)")

    t0 = time.time()
    InvertedIndex.load(out_file)
    print(f"Rechargement : {time.time() - t0:.2f} s")

    for word in terms:
        term = analyzer.normalize_term(word)
        if term is None:
            print(f"\n« {word} » est un stop word")
            continue
        print(f"\n« {word} » -> terme « {term} » : DF = {index.df(term)}, IDF = {index.idf(term):.2f}")
        for doc_id, pos in list(index.postings_of(term).items())[:3]:
            print(f"  {index.docnos[doc_id]}  tf={len(pos)}  positions={pos[:8]}  | {index.titles[doc_id][:60]}")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])
