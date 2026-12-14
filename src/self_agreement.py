"""Self-agreement between my first pass and the blind re-judge (B+ requirement).

Run from the repo root:  python src/self_agreement.py
"""
import pandas as pd
from sklearn.metrics import cohen_kappa_score

KEYS = ["qid", "doc_id"]

def clean(df):
    df = df.copy()
    df["stance"] = df.stance.astype(str).str.strip().str.lower()
    df["relevance"] = df.relevance.astype(int)
    return df

first = clean(pd.read_csv("judgments/judging_sheet.csv"))[KEYS + ["relevance", "stance", "reason"]]
second = clean(pd.read_csv("judgments/rejudge_batch1.csv"))[KEYS + ["relevance", "stance", "reason"]]
m = second.merge(first, on=KEYS, suffixes=("_2", "_1"), how="left")
assert m.relevance_1.notna().all(), "some re-judged rows were not found in the first pass"
n = len(m)
print(f"rows re-judged: {n}")

r1, r2 = m.relevance_1.astype(int), m.relevance_2.astype(int)
print("\nRELEVANCE (0/1/2)")
print("exact agreement:", round((r1 == r2).mean(), 3))
print("kappa:", round(cohen_kappa_score(r1, r2), 3),
      "| linear-weighted:", round(cohen_kappa_score(r1, r2, weights="linear"), 3),
      "| quadratic-weighted:", round(cohen_kappa_score(r1, r2, weights="quadratic"), 3))
print("kappa, relevant (1 or 2) vs not:", round(cohen_kappa_score(r1 >= 1, r2 >= 1), 3))
print(pd.crosstab(r1.rename("first pass"), r2.rename("second pass")))

print("\nSTANCE (pro/con/none)")
print("exact agreement:", round((m.stance_1 == m.stance_2).mean(), 3))
print("kappa:", round(cohen_kappa_score(m.stance_1, m.stance_2), 3))
print(pd.crosstab(m.stance_1.rename("first pass"), m.stance_2.rename("second pass")))
both = m[(r1 >= 1) & (r2 >= 1)]
print(f"\nstance among rows relevant in both passes (n={len(both)}): "
      f"agreement {round((both.stance_1 == both.stance_2).mean(), 3)}, "
      f"kappa {round(cohen_kappa_score(both.stance_1, both.stance_2), 3)}")

diff = m[(r1 != r2) | (m.stance_1 != m.stance_2)]
diff.to_csv("results/self_agreement_disagreements.csv", index=False)
print(f"\n{len(diff)} rows differ; saved to results/self_agreement_disagreements.csv")