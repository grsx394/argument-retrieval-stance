import json, sys
from pathlib import Path
import bm25s

corpus_path, index_dir, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
# mode is "text" (argument text only) or "title_text" (debate title + text)

docs = []
with open(corpus_path, encoding="utf-8") as f:
    for line in f:
        r = json.loads(line)
        docs.append(r["title"] + " " + r["text"] if mode == "title_text" else r["text"])

tokens = bm25s.tokenize(docs, stopwords="en")
retriever = bm25s.BM25()
retriever.index(tokens)
retriever.save(index_dir)
print("indexed", len(docs), "documents in mode", mode)