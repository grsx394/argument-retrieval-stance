"""Level A: alpha-nDCG with stance as the subtopic.

A result "covers" a subtopic (pro or con) if I judged it relevant (relevance >= 1) with that stance.
Each time a stance has already appeared higher in the ranking, the next result with that stance earns
less credit: its gain is multiplied by (1 - alpha) for every earlier result with the same stance.
So a top 10 that shows both sides scores higher than one that repeats a single side.
(The formula itself lives in common.py.)

Compared rankings (all reorder only the BM25 top 20, which is fully judged):
  bm25, bonus (lambda = 0.2, main rule), alternate (second rule)

Run from the repo root:  python src/alpha_ndcg.py
"""
import math
import pandas as pd
from common import (load_judged, by_question, alternate_order, alpha_dcg, alpha_ndcg,
                    sign_test, bootstrap_ci, K)
from rerank import rerank_order

LAM = 0.2
ALPHA = 0.5                    # main setting, fixed before seeing results
SENSITIVITY = [0.25, 0.75]     # reported for context only

# ---- sanity checks on the formula ---------------------------------------------------------
same = [(1, "pro")] * 3
mixed = [(1, "pro"), (1, "con"), (1, "pro")]
assert abs(alpha_dcg(same, 0.5, 3) - (1 + 0.5 / math.log2(3) + 0.25 / 2)) < 1e-9
assert alpha_dcg(mixed, 0.5, 3) > alpha_dcg(same, 0.5, 3)          # showing both sides must score higher
pool = [(1, "pro"), (1, "pro"), (1, "con"), (0, "none")]
assert abs(alpha_ndcg([(1, "pro"), (1, "con"), (1, "pro"), (0, "none")], pool, 0.5, 4) - 1.0) < 1e-9
print("formula checks passed\n")

df = load_judged()

rows = []
for qid, g in by_question(df):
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