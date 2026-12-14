import pandas as pd
from metrics import ndcg_at_k, stance_balance_at_k, both_sides_at_k
from rerank import rerank_order

pool = pd.read_csv("results/bm25_text_top20.csv")
labels = pd.read_csv("judgments/judging_sheet.csv")[["qid", "doc_id", "relevance", "stance"]]
nli = pd.read_csv("results/nli_scores.csv")[["qid", "doc_id", "nli_stance"]]

score_col = "score" if "score" in pool.columns else None
assert score_col, f"no BM25 score column; columns are {list(pool.columns)}"

df = pool.merge(labels, on=["qid", "doc_id"], how="left").merge(nli, on=["qid", "doc_id"], how="left")
assert df.relevance.notna().all() and df.nli_stance.notna().all() and len(df) == len(pool)

def evaluate(lam):
    rows = []
    for qid, g in df.groupby("qid"):
        g = g.sort_values("rank").reset_index(drop=True)
        rng = g[score_col].max() - g[score_col].min()
        g["bm25n"] = 1.0 if rng == 0 else (g[score_col] - g[score_col].min()) / rng
        order = rerank_order(g, lam)
        rels = g.relevance[order].tolist()
        st = g.stance[order].tolist()
        rows.append({"lam": lam, "qid": qid,
                     "ndcg@10": ndcg_at_k(rels, g.relevance.tolist(), 10),
                     "stance_balance@10": stance_balance_at_k(rels, st, 10),
                     "both_sides@10": both_sides_at_k(rels, st, 10)})
    return pd.DataFrame(rows)

all_res = pd.concat([evaluate(l) for l in [0.0, 0.1, 0.2, 0.3, 0.5]])
all_res.to_csv("results/reranker_by_lambda.csv", index=False)

print("MEANS BY LAMBDA (lam=0 must equal the baseline)")
print(all_res.groupby("lam")[["ndcg@10", "stance_balance@10", "both_sides@10"]].mean().round(3))
print("\nPER QUESTION at lam=0.2")
print(all_res[all_res.lam == 0.2].round(3).to_string(index=False))