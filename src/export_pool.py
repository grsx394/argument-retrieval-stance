import json, random, sys
from pathlib import Path
import bm25s
import pandas as pd

sheet_path = Path("judgments/judging_sheet.csv")
if sheet_path.exists():
    sys.exit("judging_sheet.csv already exists. Refusing to overwrite your labels.")

questions = pd.read_csv("judgments/questions.csv")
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

random.seed(0)
random.shuffle(sheet_rows)                    # hide the BM25 order from the judge
sheet_rows.sort(key=lambda r: r["qid"])       # keep each question together

Path("results").mkdir(exist_ok=True)
pd.DataFrame(pool_rows).to_csv("results/bm25_text_top20.csv", index=False)
pd.DataFrame(sheet_rows).to_csv(sheet_path, index=False, encoding="utf-8-sig")
print("questions:", len(questions), "rows in sheet:", len(sheet_rows))