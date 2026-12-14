"""Does the alpha-nDCG gain of the bonus reranker survive label noise?

Label sets (alpha = 0.5, lambda = 0.2, both fixed in advance):
  pass1      first-pass labels (the headline in Step 15)
  strict     only relevance 2 counts as relevant (tests the 1-versus-2 line, where my self-agreement was weakest)
  pass2swap  the 48 blind re-judged rows replace their first-pass labels (relevance and stance)
Each is run on all 20 questions and with the thin questions q08 and q10 left out.

Run from the repo root:  python src/alpha_ndcg_robustness.py
"""
import glob
import math
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd
from rerank import rerank_order

LAM = 0.2
ALPHA = 0.5
K = 10
THIN = ["q08", "q10"]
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
    pool, seen, chosen = list(items), {"pro": 0, "con": 0}, []
    while pool and len(chosen) < k:
        def gain(it):
            s = covers(*it)
            return (1 - alpha) ** seen[s] if s else 0.0
        best = max(pool, key=gain)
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

# ---- load -----------------------------------------------------------------------------------
frames = []
for pool_path, sheet_path in [("results/bm25_text_top20.csv", "judgments/judging_sheet.csv"),
                              ("results/bm25_text_top20_batch2.csv", "judgments/judging_sheet_batch2.csv")]:
    if Path(pool_path).exists() and Path(sheet_path).exists():
        frames.append(pd.read_csv(pool_path).merge(clean(pd.read_csv(sheet_path))[KEYS + ["relevance", "stance"]], on=KEYS))
df = pd.concat(frames, ignore_index=True)
nli = pd.concat([pd.read_csv(f) for f in glob.glob("results/nli_scores*.csv")])[KEYS + ["nli_stance"]].drop_duplicates(KEYS)
df = df.merge(nli, on=KEYS, how="left")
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
    for qid, g in d.groupby("qid"):
        g = g.sort_values("rank").reset_index(drop=True)
        rng_ = g.score.max() - g.score.min()
        g["bm25n"] = 1.0 if rng_ == 0 else (g.score - g.score.min()) / rng_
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