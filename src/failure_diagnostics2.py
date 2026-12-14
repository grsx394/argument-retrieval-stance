"""Second diagnostic: how the NLI model sees each BM25 top 10, and what the reranker swapped.

Run from the repo root:  python src/failure_diagnostics2.py
"""
import glob
from pathlib import Path
import pandas as pd
from rerank import rerank_order

LAM = 0.2
KEYS = ["qid", "doc_id"]

def clean(df):
    df = df.copy()
    df["stance"] = df.stance.astype(str).str.strip().str.lower()
    df["relevance"] = df.relevance.astype(int)
    return df

frames = []
for pool_path, sheet_path in [("results/bm25_text_top20.csv", "judgments/judging_sheet.csv"),
                              ("results/bm25_text_top20_batch2.csv", "judgments/judging_sheet_batch2.csv")]:
    if Path(pool_path).exists() and Path(sheet_path).exists():
        frames.append(pd.read_csv(pool_path).merge(clean(pd.read_csv(sheet_path))[KEYS + ["relevance", "stance"]], on=KEYS))
df = pd.concat(frames, ignore_index=True)
nli = pd.concat([pd.read_csv(f) for f in glob.glob("results/nli_scores*.csv")])[KEYS + ["nli_stance"]].drop_duplicates(KEYS)
df = df.merge(nli, on=KEYS, how="left")

def trio(d, col):
    return "/".join(str(int((d[col] == s).sum())) for s in ["pro", "con", "none"])

def items(d):
    if d.empty:
        return "-"
    return "; ".join(f"r{int(r['rank'])} rel{int(r.relevance)} me:{r.stance} NLI:{r.nli_stance}" for _, r in d.iterrows())

rows = []
for qid, g in df.groupby("qid"):
    g = g.sort_values("rank").reset_index(drop=True)
    rng = g.score.max() - g.score.min()
    g["bm25n"] = 1.0 if rng == 0 else (g.score - g.score.min()) / rng
    top = g.iloc[:10]
    new = g.loc[rerank_order(g, LAM)[:10]]
    rows.append({"qid": qid,
                 "me pro/con/none in top10": trio(top, "stance"),
                 "NLI pro/con/none in top10": trio(top, "nli_stance"),
                 "swapped IN": items(new[new["rank"] > 10]),
                 "swapped OUT": items(top[~top.index.isin(new.index)])})
out = pd.DataFrame(rows)
pd.set_option("display.width", 300)
pd.set_option("display.max_colwidth", 80)
print(out.to_string(index=False))
out.to_csv("results/failure_diagnostics2.csv", index=False)