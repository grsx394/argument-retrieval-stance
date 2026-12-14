"""Level A-: a second reranking rule, and paired significance tests.

Rules compared (all reorder only the BM25 top 20, so every result they can promote is already judged):
  bm25      the baseline ranking
  bonus     main rule: greedy selection with a stance bonus (lambda = 0.2), from rerank.py
  alternate second rule: results the NLI model calls "none" keep their BM25 positions;
            the other positions are filled by pro and con results taking turns,
            each side in BM25 order

Run from the repo root:  python src/second_rule_and_significance.py
"""
import pandas as pd
from common import load_judged, by_question, alternate_order, sign_test, bootstrap_ci
from rerank import rerank_order
from metrics import ndcg_at_k, stance_balance_at_k

LAM = 0.2

df = load_judged()

# ---- score every rule on every question -------------------------------------------------
rows = []
for qid, g in by_question(df):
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