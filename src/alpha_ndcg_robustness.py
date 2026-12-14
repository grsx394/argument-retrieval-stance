"""Does the alpha-nDCG gain of the bonus reranker survive label noise?

Label sets (alpha = 0.5, lambda = 0.2, both fixed in advance):
  pass1      first-pass labels (the headline in Step 15)
  strict     only relevance 2 counts as relevant (tests the 1-versus-2 line, where my self-agreement was weakest)
  pass2swap  the 48 blind re-judged rows replace their first-pass labels (relevance and stance)
Each is run on all 20 questions and with the thin questions q08 and q10 left out.

Run from the repo root:  python src/alpha_ndcg_robustness.py
"""
import pandas as pd
from common import (KEYS, K, clean, load_judged, by_question, alternate_order, alpha_ndcg,
                    sign_test, bootstrap_ci)
from rerank import rerank_order

LAM = 0.2
ALPHA = 0.5
THIN = ["q08", "q10"]

df = load_judged()
second = clean(pd.read_csv("judgments/rejudge_batch1.csv"))[KEYS + ["relevance", "stance"]]

def label_set(name):
    d = df.copy()
    if name == "pass2swap":
        d = d.merge(second, on=KEYS, how="left", suffixes=("", "_2"))
        has = d.relevance_2.notna()
        d.loc[has, "relevance"] = d.loc[has, "relevance_2"].astype(int)
        d.loc[has, "stance"] = d.loc[has, "stance_2"]
        d = d.drop(columns=["relevance_2", "stance_2"])
    d["cov"] = (d.relevance >= 2).astype(int) if name == "strict" else (d.relevance >= 1).astype(int)
    return d

def per_question(d):
    rows = []
    for qid, g in by_question(d):
        pool_items = list(zip(g["cov"], g.stance))
        row = {"qid": qid}
        for name, order in {"bm25": list(g.index), "bonus": rerank_order(g, LAM), "alternate": alternate_order(g)}.items():
            r = g.loc[order]
            row[name] = alpha_ndcg(list(zip(r["cov"], r.stance)), pool_items, ALPHA)
        rows.append(row)
    return pd.DataFrame(rows)

out = []
for name in ["pass1", "strict", "pass2swap"]:
    res = per_question(label_set(name))
    for scope, d in [("all 20", res), ("without q08, q10", res[~res.qid.isin(THIN)])]:
        diff = (d.bonus - d.bm25).to_numpy()
        w, l, p = sign_test(diff)
        lo, hi = bootstrap_ci(diff)
        out.append({"label set": name, "questions": scope, "n": len(d),
                    "BM25": d.bm25.mean(), "bonus": d.bonus.mean(), "diff": diff.mean(),
                    "wins/losses/ties": f"{w}/{l}/{len(diff) - w - l}", "sign p": p,
                    "CI low": lo, "CI high": hi,
                    "alternate diff": (d.alternate - d.bm25).mean()})
out = pd.DataFrame(out)
pd.set_option("display.width", 250)
print(f"alpha-nDCG@{K}, alpha = {ALPHA}, lambda = {LAM}: bonus rule vs BM25 under different label sets")
print(out.round(3).to_string(index=False))
out.to_csv("results/alpha_ndcg_robustness.csv", index=False)