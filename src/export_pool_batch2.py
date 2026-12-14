import json, random, sys
from pathlib import Path
import bm25s
import pandas as pd

sheet_path = Path("judgments/judging_sheet_batch2.csv")
if sheet_path.exists():
    sys.exit("judging_sheet_batch2.csv already exists. Refusing to overwrite your labels.")

questions = pd.read_csv("judgments/questions.csv")
questions = questions[questions.qid.isin([f"q{i}" for i in range(13, 21)])]
assert len(questions) == 8, f"expected 8 questions, found {len(questions)}"

docs = [json.loads(l) for l in open("data/args_filtered.jsonl", encoding="utf-8")]
retriever = bm25s.BM25.load("indexes/bm25_text")

K = 20
pool_rows, sheet_rows = [], []
for _, q in questions.iterrows():
    tokens = bm25s.tokenize(q["query"], stopwords="en")
    idx, scores = retriever.retrieve(tokens, k=K)
    for rank, (i, s) in enumerate(zip(idx[0], scores[0]), 1):
        d = docs[i]
        pool_rows.append({"qid": q["qid"], "rank": rank, "score": float(s), "doc_id": d["id"]})
        sheet_rows.append({"qid": q["qid"], "query": q["query"], "doc_id": d["id"],
                           "title": d["title"], "text": d["text"],
                           "relevance": "", "stance": "", "reason": ""})

random.seed(1)
random.shuffle(sheet_rows)
sheet_rows.sort(key=lambda r: r["qid"])

pd.DataFrame(pool_rows).to_csv("results/bm25_text_top20_batch2.csv", index=False)
pd.DataFrame(sheet_rows).to_csv(sheet_path, index=False, encoding="utf-8-sig")
print("questions:", len(questions), "rows in sheet:", len(sheet_rows))