"""Level A-: a second reranking rule, and paired significance tests.

Rules compared (all reorder only the BM25 top 20, so every result they can promote is already judged):
  bm25      the baseline ranking
  bonus     main rule: greedy selection with a stance bonus (lambda = 0.2), from rerank.py
  alternate second rule: results the NLI model calls "none" keep their BM25 positions;
            the other positions are filled by pro and con results taking turns,
            each side in BM25 order

Run from the repo root:  python src/second_rule_and_significance.py
"""
import glob
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd
from rerank import rerank_order
from metrics import ndcg_at_k, stance_balance_at_k

LAM = 0.2
KEYS = ["qid", "doc_id"]
N_BOOT = 10000
SEED = 0
EPS = 1e-9

def clean(df):
    df = df.copy()
    df["stance"] = df.stance.astype(str).str.strip().str.lower()
    df["relevance"] = df.relevance.astype(int)
    return df

def alternate_order(g):
    """g has index 0..19 in BM25 order. Returns the new order as a list of index labels."""
    st = g["nli_stance"].fillna("none")
    sides = [[i for i in g.index if st[i] == "pro"], [i for i in g.index if st[i] == "con"]]
    # start with the side whose best result ranks higher in BM25
    if sides[0] and (not sides[1] or sides[0][0] < sides[1][0]):
        turn = 0
    else:
        turn = 1
    order = []
    for i in g.index:
        if st[i] not in ("pro", "con"):
            order.append(i)                      # "none" keeps its BM25 position
            continue
        if not sides[turn]:
            turn = 1 - turn                      # this side ran out: the other continues
        order.append(sides[turn].pop(0))
        turn = 1 - turn
    return order

def sign_test(diff):
    """Two-sided exact sign test: do wins and losses split like a fair coin? Ties are ignored."""
    w, l = int((diff > EPS).sum()), int((diff < -EPS).sum())
    n = w + l
    if n == 0:
        return w, l, 1.0
    k = min(w, l)
    p = min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n)
    return w, l, p

def bootstrap_ci(diff):
    """Resample the questions with replacement; 95% interval of the mean difference."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)

# ---- load pools, my labels, NLI labels -------------------------------------------------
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

# ---- score every rule on every question -------------------------------------------------
rows = []
for qid, g in df.groupby("qid"):
    g = g.sort_values("rank").reset_index(drop=True)
    rng_ = g.score.max() - g.score.min()
    g["bm25n"] = 1.0 if rng_ == 0 else (g.score - g.score.min()) / rng_
    all_gains = list(g.relevance)
    orders = {"bm25": list(g.index),
              "bonus": rerank_order(g, LAM),
              "alternate": alternate_order(g)}
    row = {"qid": qid, "batch": g.batch.iloc[0]}
    for name, order in orders.items():
        r = g.loc[order]
        row[f"ndcg_{name}"] = ndcg_at_k(list(r.relevance), all_gains, 10)
        row[f"balance_{name}"] = stance_balance_at_k(list(r.relevance), list(r.stance), 10)
    rows.append(row)
res = pd.DataFrame(rows)
res.to_csv("results/second_rule_per_question.csv", index=False)

pd.set_option("display.width", 200)
print("Mean over questions")
means = []
for label, d in [("batch1", res[res.batch == "batch1"]), ("batch2", res[res.batch == "batch2"]), ("all 20", res)]:
    means.append({"set": label, **{c: d[c].mean() for c in res.columns if c.startswith(("ndcg_", "balance_"))}})
print(pd.DataFrame(means).round(3).to_string(index=False))

# ---- paired tests on all 20 questions ---------------------------------------------------
print("\nPaired tests over the 20 questions (difference = rule minus comparison)")
tests = []
for metric in ["ndcg", "balance"]:
    for a, b in [("bonus", "bm25"), ("alternate", "bm25"), ("alternate", "bonus")]:
        diff = (res[f"{metric}_{a}"] - res[f"{metric}_{b}"]).to_numpy()
        w, l, p = sign_test(diff)
        lo, hi = bootstrap_ci(diff)
        tests.append({"metric": metric, "comparison": f"{a} vs {b}", "mean diff": diff.mean(),
                      "wins": w, "losses": l, "ties": len(diff) - w - l, "sign p": p,
                      "95% CI low": lo, "95% CI high": hi})
tests = pd.DataFrame(tests)
print(tests.round(3).to_string(index=False))
tests.to_csv("results/significance_tests.csv", index=False)