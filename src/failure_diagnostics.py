"""Why does the reranker help on some questions and not others?

For each question: which side is under-represented in the BM25 top 10 (by my labels),
where the missing-side relevant results sit, whether the NLI model labels them
correctly, and whether the bonus was big enough to lift them.

Run from the repo root:  python src/failure_diagnostics.py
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

def counts(d):
    rel = d[d.relevance >= 1]
    return int((rel.stance == "pro").sum()), int((rel.stance == "con").sum())

rows = []
for qid, g in df.groupby("qid"):
    g = g.sort_values("rank").reset_index(drop=True)
    rng = g.score.max() - g.score.min()
    g["bm25n"] = 1.0 if rng == 0 else (g.score - g.score.min()) / rng
    top, low = g.iloc[:10], g.iloc[10:]
    p, c = counts(top)
    minority = "pro" if p < c else ("con" if c < p else "-")
    cand = low[(low.relevance >= 1) & (low.stance == minority)]
    cutoff = top.bm25n.iloc[-1]
    gap = None if cand.empty else round(cutoff - cand.bm25n.max(), 2)
    new = g.loc[rerank_order(g, LAM)[:10]]
    p2, c2 = counts(new)
    swapped = new[new["rank"] > 10]
    good = int(((swapped.relevance >= 1) & (swapped.stance == minority)).sum())
    rows.append({"qid": qid, "top10 pro/con": f"{p}/{c}", "missing side": minority,
                 "missing-side results at 11-20": len(cand),
                 "NLI gets them right": int((cand.nli_stance == minority).sum()),
                 "bm25n gap to rank 10": gap,
                 "after rerank pro/con": f"{p2}/{c2}",
                 "swapped in": len(swapped), "swapped in & missing side": good})
out = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(out.to_string(index=False))
out.to_csv("results/failure_diagnostics.csv", index=False)