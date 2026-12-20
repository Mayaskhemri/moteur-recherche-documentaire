# Lance les 25 questions de queries.txt
import sys

from ri.index import InvertedIndex
from ri.preprocess import Analyzer, Stemmer, load_stopwords
from ri.search import Searcher
from ri.topics import load_topics, topic_to_query


def main(argv: list[str]) -> None:
    opts = {a[2:].split("=", 1)[0]: a.split("=", 1)[1] for a in argv if a.startswith("--") and "=" in a}
    args = [a for a in argv if not a.startswith("--")]
    top = int(opts.get("top", 5))
    if len(args) < 4:
        sys.exit(__doc__)
    index = InvertedIndex.load(args[0])
    searcher = Searcher(index, Analyzer(load_stopwords(args[1]), Stemmer(args[2])))
    for num, text in load_topics(args[3]):
        query = topic_to_query(text)
        res = searcher.run(query, "OR")
        print(f"\n[{num}] {text}")
        print(f"     requête : {query}")
        print(f"     {len(res.hits)} document(s), {res.elapsed_ms:.0f} ms")
        for rank, (d, score) in enumerate(res.hits[:top], 1):
            print(f"     {rank}. {score:6.3f}  {index.docnos[d]}  {index.display_title(d, 70)}")


if __name__ == "__main__":
    main(sys.argv[1:])
