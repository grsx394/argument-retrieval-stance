"""Helpers shared by the analysis scripts.

  load_judged()      the judged BM25 top-20 pools with my labels and the NLI stance labels
  by_question()      one frame per question, in BM25 order, with the normalized BM25 score bm25n
  alternate_order()  the second reranking rule
  alpha_ndcg()       alpha-nDCG with stance as the subtopic
  sign_test(), bootstrap_ci()   paired significance tests over questions
"""
import glob
import math
from math import comb
from pathlib import Path
import numpy as np
import pandas as pd

KEYS = ["qid", "doc_id"]
BATCHES = [("results/bm25_text_top20.csv", "judgments/judging_sheet.csv", "batch1"),
           ("results/bm25_text_top20_batch2.csv", "judgments/judging_sheet_batch2.csv", "batch2")]
K = 10
N_BOOT = 10000
SEED = 0
EPS = 1e-9


def clean(df):
    """Lower-case and strip the stance labels; make relevance an integer."""
    df = df.copy()
    df["stance"] = df.stance.astype(str).str.strip().str.lower()
    df["relevance"] = df.relevance.astype(int)
    return df


def load_judged():
    """Pooled BM25 top-20 results with my relevance and stance (columns relevance, stance),
    the batch name (batch) and the NLI model's stance (nli_stance)."""
    frames = []
    for pool_path, sheet_path, batch in BATCHES:
        if Path(pool_path).exists() and Path(sheet_path).exists():
            f = pd.read_csv(pool_path).merge(
                clean(pd.read_csv(sheet_path))[KEYS + ["relevance", "stance"]], on=KEYS)
            f["batch"] = batch
            frames.append(f)
    df = pd.concat(frames, ignore_index=True)
    nli = pd.concat([pd.read_csv(f) for f in glob.glob("results/nli_scores*.csv")])
    return df.merge(nli[KEYS + ["nli_stance"]].drop_duplicates(KEYS), on=KEYS, how="left")


def by_question(df):
    """Yield (qid, g): g is that question's 20 results in BM25 order with a fresh 0..19 index and
    bm25n = BM25 score min-max normalized within the question (0 to 1)."""
    for qid, g in df.groupby("qid"):
        g = g.sort_values("rank").reset_index(drop=True)
        spread = g.score.max() - g.score.min()
        g["bm25n"] = 1.0 if spread == 0 else (g.score - g.score.min()) / spread
        yield qid, g


def alternate_order(g):
    """Second rule. Results the NLI model calls "none" keep their BM25 positions; the other positions
    are filled by pro and con results taking turns, each side in BM25 order. Returns index labels."""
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


# ---- alpha-nDCG: a result covers the subtopic "pro" or "con" if it is relevant with that stance -----
def covers(rel, stance):
    return stance if (rel >= 1 and stance in ("pro", "con")) else None


def alpha_dcg(items, alpha, k=K):
    """items: list of (relevance, stance) in ranked order. Each earlier result with the same stance
    multiplies a result's gain by (1 - alpha); gains are discounted by log2(rank + 1)."""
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
    """Best achievable alpha-DCG from the pooled results, built greedily (the exact optimum is NP-hard)."""
    pool, seen, chosen = list(items), {"pro": 0, "con": 0}, []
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


# ---- paired tests over questions --------------------------------------------------------------------
def sign_test(diff):
    """Two-sided exact sign test: do wins and losses split like a fair coin? Ties are ignored.
    Returns (wins, losses, p)."""
    w, l = int((diff > EPS).sum()), int((diff < -EPS).sum())
    n = w + l
    if n == 0:
        return w, l, 1.0
    k = min(w, l)
    return w, l, min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2 ** n)


def bootstrap_ci(diff):
    """Resample the questions with replacement; 95% interval of the mean difference."""
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(diff), size=(N_BOOT, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)