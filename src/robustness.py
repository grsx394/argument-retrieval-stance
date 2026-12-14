"""BM25 vs reranker under three label sets (label-noise robustness).

  pass1      first-pass labels, graded gain 0/1/2  (the headline)
  binary     same labels, gain 1 if relevance >= 1 else 0
  pass2swap  the blind re-judged rows replace their first-pass labels

Run from the repo root:  python src/robustness.py [--exclude q08,q10]
"""
import argparse, glob
from pathlib import Path
import pandas as pd
from metrics import ndcg_at_k, stance_balance_at_k
from rerank import rerank_order

LAM = 0.2          # fixed in advance
KEYS = ["qid", "doc_id"]

ap = argparse.ArgumentParser()
ap.add_argument("--exclude", default="", help="comma-separated qids to leave out")
ap.add_argument("--batch", default="all", choices=["all", "batch1", "batch2"])
args = ap.parse_args()
exclude = [q for q in args.exclude.split(",") if q]

def clean(df):
    df = df.copy()
    df["stance"] = df.stance.astype(str).str.strip().str.lower()
    df["relevance"] = df.relevance.astype(int)
    return df

batches = [("results/bm25_text_top20.csv", "judgments/judging_sheet.csv", "batch1")]
if Path("results/bm25_text_top20_batch2.csv").exists() and Path("judgments/judging_sheet_batch2.csv").exists():
    batches.append(("results/bm25_text_top20_batch2.csv", "judgments/judging_sheet_batch2.csv", "batch2"))

frames = []
for pool_path, sheet_path, tag in batches:
    pool = pd.read_csv(pool_path)
    sheet = pd.read_csv(sheet_path)
    if sheet.relevance.isna().any():
        print(f"{tag}: sheet not fully labeled yet, skipped")
        continue
    lab = clean(sheet)[KEYS + ["relevance", "stance"]]
    df = pool.merge(lab, on=KEYS, how="left")
    df["batch"] = tag
    frames.append(df)
df = pd.concat(frames, ignore_index=True)

nli = pd.concat([pd.read_csv(f) for f in glob.glob("results/nli_scores*.csv")])
nli = nli[KEYS + ["nli_stance"]].drop_duplicates(KEYS)
df = df.merge(nli, on=KEYS, how="left")
if args.batch != "all":
    df = df[df.batch == args.batch]
assert df.relevance.notna().all(), "unlabeled pooled results"
assert df.nli_stance.notna().all(), "missing NLI scores (batch 2 needs its own scoring run)"
if exclude:
    df = df[~df.qid.isin(exclude)]
print("questions:", df.qid.nunique(), "| rows:", len(df), "| excluded:", exclude or "none")

second = clean(pd.read_csv("judgments/rejudge_batch1.csv"))[KEYS + ["relevance", "stance"]]

def label_set(name):
    d = df.copy()
    if name == "pass2swap":
        d = d.merge(second, on=KEYS, how="left", suffixes=("", "_2"))
        has = d.relevance_2.notna()
        d.loc[has, "relevance"] = d.loc[has, "relevance_2"].astype(int)
        d.loc[has, "stance"] = d.loc[has, "stance_2"]
        d = d.drop(columns=["relevance_2", "stance_2"])
    d["gain"] = (d.relevance >= 1).astype(int) if name == "binary" else d.relevance
    return d

def per_question(d, lam):
    rows = []
    for qid, g in d.groupby("qid"):
        g = g.sort_values("rank").reset_index(drop=True)
        rng = g.score.max() - g.score.min()
        g["bm25n"] = 1.0 if rng == 0 else (g.score - g.score.min()) / rng
        order = rerank_order(g, lam)
        o = g.loc[order]
        rows.append({"qid": qid,
                     "ndcg": ndcg_at_k(o.gain.tolist(), g.gain.tolist(), 10),
                     "balance": stance_balance_at_k(o.relevance.tolist(), o.stance.tolist(), 10)})
    return pd.DataFrame(rows).set_index("qid")

out, detail = [], []
for name in ["pass1", "binary", "pass2swap"]:
    d = label_set(name)
    base, rer = per_question(d, 0.0), per_question(d, LAM)
    diff = rer - base
    out.append({"label set": name,
                "BM25 nDCG": base.ndcg.mean(), "reranker nDCG": rer.ndcg.mean(), "diff nDCG": diff.ndcg.mean(),
                "BM25 balance": base.balance.mean(), "reranker balance": rer.balance.mean(), "diff balance": diff.balance.mean(),
                "nDCG better/same/worse": f"{(diff.ndcg > 1e-9).sum()}/{(diff.ndcg.abs() <= 1e-9).sum()}/{(diff.ndcg < -1e-9).sum()}",
                "balance better/same/worse": f"{(diff.balance > 1e-9).sum()}/{(diff.balance.abs() <= 1e-9).sum()}/{(diff.balance < -1e-9).sum()}"})
    x = base.add_suffix("_bm25").join(rer.add_suffix("_rerank")); x["label_set"] = name
    detail.append(x.reset_index())

res = pd.DataFrame(out)
pd.set_option("display.width", 250)
print(f"\nlambda = {LAM}")
print(res.round(3).to_string(index=False))
res.to_csv("results/robustness.csv", index=False)
pd.concat(detail).to_csv("results/robustness_per_question.csv", index=False)