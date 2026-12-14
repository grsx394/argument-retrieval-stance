"""Level A: alpha-nDCG with stance as the subtopic.

A result "covers" a subtopic (pro or con) if I judged it relevant (relevance >= 1) with that stance.
Each time a stance has already appeared higher in the ranking, the next result with that stance earns
less credit: its gain is multiplied by (1 - alpha) for every earlier result with the same stance.
So a top 10 that shows both sides scores higher than one that repeats a single side.

Compared rankings (all reorder only the BM25 top 20, which is fully judged):
  bm25, bonus (lambda = 0.2, main rule), alternate (second rule)

Run from the repo root:  python src/alpha_ndcg.py
"""
import glob
import math
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd
from rerank import rerank_order

LAM = 0.2
ALPHA = 0.5                    # main setting, fixed before seeing results
SENSITIVITY = [0.25, 0.75]     # reported for context only
K = 10
KEYS = ["qid", "doc_id"]
N_BOOT = 10000
SEED = 0
EPS = 1e-9

def clean(df):
    df = df.copy()
    df["stance"] = df.stance.astype(str).str.strip().str.lower()
    df["relevance"] = df.relevance.astype(int)
    return df

def covers(rel, stance):
    return stance if (rel >= 1 and stance in ("pro", "con")) else None

def alpha_dcg(items, alpha, k=K):
    """items: list of (relevance, stance) in ranked order. Sum of discounted, redundancy-penalized gains."""
    seen = {"pro": 0, "con": 0}
    total = 0.0
    for pos, (rel, stance) in enumerate(items[:k]):
        s = covers(rel, stance)
        gain = 0.0
        if s:
            gain = (1 - alpha) ** seen[s]
            seen[s] += 1
        total += gain / math.log2(pos + 2)
    return total

def ideal_alpha_dcg(items, alpha, k=K):
    """Best achievable alpha-DCG from the pooled results, built greedily (the exact optimum is NP-hard;
    greedy is the standard way to approximate it)."""
    pool = list(items)
    seen = {"pro": 0, "con": 0}
    chosen = []
    while pool and len(chosen) < k:
        def gain(it):
            s = covers(*it)
            return (1 - alpha) ** seen[s] if s else 0.0
        best = max(pool, key=gain)               # ties: earliest in the pool (BM25 order)
        s = covers(*best)
        if s:
            seen[s] += 1
        chosen.append(best)
        pool.remove(best)
    return alpha_dcg(chosen, alpha, k)

def alpha_ndcg(items, pool_items, alpha, k=K):
    ideal = ideal_alpha_dcg(pool_items, alpha, k)
    return alpha_dcg(items, alpha, k) / ideal if ideal > 0 else 0.0

def alternate_order(g):
    st = g["nli_stance"].fillna("none")
    sides = [[i for i in g.index if st[i] == "pro"], [i for i in g.index if st[i] == "con"]]
    turn = 0 if (sides[0] and (not sides[1] or sides[0][0] < sides[1][0])) else 1
    order = []
    for i in g.index:
        if st[i] not in ("pro", "con"):
            order.append(i)
            continue
        if not sides[turn]:
            turn = 1 - turn
        order.append(sides[turn].pop(0))
        turn = 1 - turn
    return order

def sign_test(diff):
    w, l = int((diff > EPS).sum()), int((diff < -EPS).sum())
    n = w + l
    if n == 0:
        return w, l, 1.0
    k = min(w, l)
    return w, l, min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n)

def bootstrap_ci(diff):
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)

# ---- sanity checks on the formula ---------------------------------------------------------
same = [(1, "pro")] * 3
mixed = [(1, "pro"), (1, "con"), (1, "pro")]
assert abs(alpha_dcg(same, 0.5, 3) - (1 + 0.5 / math.log2(3) + 0.25 / 2)) < 1e-9
assert alpha_dcg(mixed, 0.5, 3) > alpha_dcg(same, 0.5, 3)          # showing both sides must score higher
pool = [(1, "pro"), (1, "pro"), (1, "con"), (0, "none")]
assert abs(alpha_ndcg([(1, "pro"), (1, "con"), (1, "pro"), (0, "none")], pool, 0.5, 4) - 1.0) < 1e-9
print("formula checks passed\n")

# ---- load pools, my labels, NLI labels -----------------------------------------------------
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

rows = []
for qid, g in df.groupby("qid"):
    g = g.sort_values("rank").reset_index(drop=True)
    rng_ = g.score.max() - g.score.min()
    g["bm25n"] = 1.0 if rng_ == 0 else (g.score - g.score.min()) / rng_
    pool_items = list(zip(g.relevance, g.stance))
    orders = {"bm25": list(g.index), "bonus": rerank_order(g, LAM), "alternate": alternate_order(g)}
    row = {"qid": qid, "batch": g.batch.iloc[0]}
    for name, order in orders.items():
        r = g.loc[order]
        items = list(zip(r.relevance, r.stance))
        for a in [ALPHA] + SENSITIVITY:
            row[f"alpha{a}_{name}"] = alpha_ndcg(items, pool_items, a)
    rows.append(row)
res = pd.DataFrame(rows)
res.to_csv("results/alpha_ndcg_per_question.csv", index=False)

pd.set_option("display.width", 200)
print(f"Mean alpha-nDCG@{K} (alpha = {ALPHA}) over questions")
out = []
for label, d in [("batch1", res[res.batch == "batch1"]), ("batch2", res[res.batch == "batch2"]), ("all 20", res)]:
    out.append({"set": label, **{n: d[f"alpha{ALPHA}_{n}"].mean() for n in ["bm25", "bonus", "alternate"]}})
print(pd.DataFrame(out).round(3).to_string(index=False))

print("\nSensitivity to alpha (all 20 questions)")
sens = [{"alpha": a, **{n: res[f"alpha{a}_{n}"].mean() for n in ["bm25", "bonus", "alternate"]}} for a in [ALPHA] + SENSITIVITY]
print(pd.DataFrame(sens).sort_values("alpha").round(3).to_string(index=False))

print(f"\nPaired tests over the 20 questions, alpha = {ALPHA} (difference = first minus second)")
tests = []
for a_, b_ in [("bonus", "bm25"), ("alternate", "bm25"), ("alternate", "bonus")]:
    diff = (res[f"alpha{ALPHA}_{a_}"] - res[f"alpha{ALPHA}_{b_}"]).to_numpy()
    w, l, p = sign_test(diff)
    lo, hi = bootstrap_ci(diff)
    tests.append({"comparison": f"{a_} vs {b_}", "mean diff": diff.mean(), "wins": w, "losses": l,
                  "ties": len(diff) - w - l, "sign p": p, "95% CI low": lo, "95% CI high": hi})
tests = pd.DataFrame(tests)
print(tests.round(3).to_string(index=False))
tests.to_csv("results/alpha_ndcg_tests.csv", index=False)