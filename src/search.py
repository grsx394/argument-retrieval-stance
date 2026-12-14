import json, sys
import bm25s

index_dir, corpus_path, query = sys.argv[1], sys.argv[2], sys.argv[3]
k = int(sys.argv[4]) if len(sys.argv) > 4 else 10

docs = [json.loads(l) for l in open(corpus_path, encoding="utf-8")]
retriever = bm25s.BM25.load(index_dir)
q = bm25s.tokenize(query, stopwords="en")
idx, scores = retriever.retrieve(q, k=k)
for rank, (i, s) in enumerate(zip(idx[0], scores[0]), 1):
    d = docs[i]
    print(rank, round(float(s), 2), d["stance"], "|", d["title"], "|", d["text"][:150].replace("\n", " "))