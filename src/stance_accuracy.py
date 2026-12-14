import pandas as pd

labels = pd.read_csv("judgments/judging_sheet.csv")[["qid", "doc_id", "relevance", "stance"]]
nli = pd.read_csv("results/nli_scores.csv")[["qid", "doc_id", "nli_stance"]]
df = labels.merge(nli, on=["qid", "doc_id"], how="left")
assert df.nli_stance.notna().all() and len(df) == 240

def report(d, title):
    print(f"\n{title}  (n={len(d)})")
    print("accuracy:", round((d.stance == d.nli_stance).mean(), 3))
    print(pd.crosstab(d.stance.rename("my label"), d.nli_stance.rename("NLI"), margins=True))

report(df, "ALL results")
report(df[df.relevance >= 1], "RELEVANT results only (relevance >= 1)")

# accuracy on pro/con results only, where the model must pick a side
pc = df[(df.relevance >= 1) & df.stance.isin(["pro", "con"])]
print("\nOf my pro/con labels, share the model labels:",
      pc.nli_stance.value_counts(normalize=True).round(3).to_dict())
print("\nPer question accuracy (relevant only):")
print(df[df.relevance >= 1].assign(ok=lambda x: x.stance == x.nli_stance)
      .groupby("qid").ok.mean().round(2).to_string())