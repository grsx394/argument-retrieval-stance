"""Oracle test: the same reranker (lambda = 0.2), but fed MY stance labels instead of the NLI model's.

If balance improves a lot, the idea works and the NLI model is the bottleneck.
If it barely moves, the rule itself is the limit.

Run from the repo root:  python src/oracle_test.py
"""
import glob
from pathlib import Path
import pandas as pd
from rerank import rerank_order
from metrics import stance_balance_at_k

LAM = 0.2
KEYS = ["qid", "doc_id"]

def clean(df):
    df = df.copy()
    df["stance"] = df.stance.astype(str).str.strip().str.lower()
    df["relevance"] = df.relevance.astype(int)
    return df

frames = []
for pool_path, sheet_path, batch in [("results/bm25_text_top20.csv", "judgments/judging_sheet.csv", "batch1"),
                                     ("results/bm25_text_top20_batch2.csv", "judgments/judging_sheet_batch2.csv", "batch2")]:
    if Path(pool_path).exists() and Path(sheet_path).exists():
        f = pd.read_csv(pool_path).merge(clean(pd.read_csv(sheet_path))[KEYS + ["relevance", "stance"]], on=KEYS)
        f["batch"] = batch
        frames.append(f)
df = pd.concat(frames, ignore_index=True)
nli = pd.concat([pd.read_csv(f) for f in glob.glob("results/nli_scores*.csv")])[KEYS + ["nli_stance"]].drop_duplicates(KEYS)
df = df.merge(nli, on=KEYS, how="left")

def balance(d):
    return stance_balance_at_k(list(d.relevance), list(d.stance), 10)

rows = []
for qid, g in df.groupby("qid"):
    g = g.sort_values("rank").reset_index(drop=True)
    rng = g.score.max() - g.score.min()
    g["bm25n"] = 1.0 if rng == 0 else (g.score - g.score.min()) / rng
    base = g.iloc[:10]
    row = {"qid": qid, "batch": g.batch.iloc[0], "bm25": balance(base)}
    for name, col in [("with NLI", "nli_stance"), ("with my labels", "stance")]:
        h = g.copy()
        h["nli_stance"] = h[col]          # rerank_order reads this column
        order = rerank_order(h, LAM)
        row[name] = balance(g.loc[order])
    rows.append(row)
out = pd.DataFrame(rows)
print(out.round(3).to_string(index=False))
print()
print(out.groupby("batch")[["bm25", "with NLI", "with my labels"]].mean().round(3))
print("\nall 20:", out[["bm25", "with NLI", "with my labels"]].mean().round(3).to_dict())
out.to_csv("results/oracle_test.csv", index=False)