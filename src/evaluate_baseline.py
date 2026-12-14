import pandas as pd
from metrics import ndcg_at_k, stance_balance_at_k, both_sides_at_k

pool = pd.read_csv("results/bm25_text_top20.csv")
labels = pd.read_csv("judgments/judging_sheet.csv")[["qid", "doc_id", "relevance", "stance"]]
df = pool.merge(labels, on=["qid", "doc_id"], how="left")

assert df.relevance.notna().all(), "some pooled results have no label"
assert len(df) == len(pool), "merge changed the row count"

rows = []
for qid, g in df.groupby("qid"):
    g = g.sort_values("rank")
    rels, st = g.relevance.tolist(), g.stance.tolist()
    rows.append({
        "qid": qid,
        "ndcg@10": ndcg_at_k(rels, rels, 10),
        "stance_balance@10": stance_balance_at_k(rels, st, 10),
        "both_sides@10": both_sides_at_k(rels, st, 10),
        "n_rel2_top20": sum(r == 2 for r in rels),
    })

out = pd.DataFrame(rows)
out.to_csv("results/bm25_baseline_metrics.csv", index=False)
print(out.round(3).to_string(index=False))
print("\nMEAN\n", out.drop(columns="qid").mean().round(3).to_string())