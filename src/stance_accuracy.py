import glob
import pandas as pd

KEYS = ["qid", "doc_id"]
labels = pd.concat([pd.read_csv("judgments/judging_sheet.csv"),
                    pd.read_csv("judgments/judging_sheet_batch2.csv")])[KEYS + ["relevance", "stance"]]
labels["stance"] = labels.stance.astype(str).str.strip().str.lower()
nli = pd.concat([pd.read_csv(f) for f in glob.glob("results/nli_scores*.csv")])[KEYS + ["nli_stance"]]
nli = nli.drop_duplicates(KEYS)
df = labels.merge(nli, on=KEYS, how="left")
assert df.nli_stance.notna().all() and len(df) == 400
df["batch"] = df.qid.str[1:].astype(int).map(lambda n: "batch2" if n >= 13 else "batch1")

def report(d, title):
    print(f"\n{title}  (n={len(d)})")
    print("accuracy:", round((d.stance == d.nli_stance).mean(), 3))
    print(pd.crosstab(d.stance.rename("my label"), d.nli_stance.rename("NLI"), margins=True))
    dec = d[d.nli_stance.isin(["pro", "con"])]
    print("when the model picks a side, it is right:", round((dec.stance == dec.nli_stance).mean(), 3), f"(n={len(dec)})")

for name, d in [("ALL", df), ("BATCH 1", df[df.batch == "batch1"]), ("BATCH 2", df[df.batch == "batch2"])]:
    report(d[d.relevance >= 1], f"{name}, relevant only")

print("\nPer question accuracy (relevant only):")
r = df[df.relevance >= 1].assign(ok=lambda x: x.stance == x.nli_stance)
print(r.groupby("qid").ok.mean().round(2).to_string())