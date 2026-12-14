# Stance-aware argument retrieval on args.me

A small benchmark, plus one implemented component, for retrieving arguments on controversial questions such as "Should the death penalty be abolished?". The baseline is BM25 keyword search over the [args.me corpus](https://doi.org/10.5281/zenodo.4139439). The component is a zero-shot natural-language-inference (NLI) stance reranker that reorders the BM25 top 20 so that both sides of a question appear near the top. Course project for CS6200 Information Retrieval, Northeastern University.

## Main findings

20 questions, 400 judged results (the full BM25 top 20 per question), all judged by one annotator. The reranker's bonus is fixed at 0.2 before any results were seen. "Bonus rule" is the main reranker; "alternate rule" is a second rule that keeps results the NLI model calls "none" in place and alternates pro and con results in the other positions. Differences are paired over questions; p-values are two-sided exact sign tests.

| Metric (mean over 20 questions) | BM25 | Bonus rule | Alternate rule |
| --- | --- | --- | --- |
| nDCG@10 | 0.700 | 0.707 (+0.006, p = 0.092) | 0.711 (+0.010, p = 0.210) |
| Stance balance@10 | 0.644 | 0.682 (+0.038, p = 0.453) | 0.710 (+0.065, p = 0.180) |
| alpha-nDCG@10 (alpha = 0.5) | 0.825 | 0.850 (+0.024, p = 0.013) | 0.862 (+0.037, p = 0.481) |

- **The bonus rule gives a small, consistent gain in alpha-nDCG** (14 questions better, 3 worse, 3 tied; 95% bootstrap interval 0.011 to 0.039). The gain keeps its size under alternative label sets (+0.016 to +0.025), but its sign-test significance does not (p from 0.013 to 0.092). The evidence supports a small positive effect, not a firm one.
- **It does not significantly change nDCG@10 or stance balance**, so it costs no relevance but mostly changes the order of results within the top 10.
- **The stance gain did not replicate across batches.** Stance balance rose on the first 12 questions (0.643 to 0.724) and fell on the last 8 (0.646 to 0.618).
- **The NLI model is the bottleneck.** Its stance label matches mine on 71% of relevant results (majority baseline 53%; 89% when it picks a side). With my own stance labels the same reranker reaches stance balance 0.859, against 0.644 for BM25.
- **Label reliability.** Re-judging 48 results blind after a week gave Cohen's kappa 0.34 for relevance and 0.72 for stance, so relevance grades are the noisier measurement.

Measures: nDCG@10 uses graded relevance (0, 1, 2); stance balance@10 is 2 x min(pro, con) / (pro + con) among relevant results in the top 10; alpha-nDCG@10 treats pro and con as subtopics and discounts a result whose stance already appeared higher up.

## Method in brief

1. **Corpus.** args.me v1.0-cleaned, 382,545 arguments. Arguments under 15 words and exact duplicates are removed, leaving 314,451. The corpus's own pro/con labels are toward the debate title, not toward a question, so stance is judged against the wording of each question.
2. **Questions.** 20 controversial questions in `judgments/questions.csv`. Each has a one-sentence claim restating the question in `judgments/claims.csv` (pro means the argument agrees with the claim).
3. **Retrieval.** BM25 (the `bm25s` library, English stop words, no stemming) over argument text.
4. **Judging.** For each question the full BM25 top 20 is judged for relevance (0 = off topic or setup with no position; 1 = takes a position but gives no reason; 2 = takes a position and gives at least one stated reason) and stance (pro, con, none). The reranker only reorders the top 20, so every result it can promote is judged.
5. **Stance model.** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, zero-shot: the argument is the premise, the claim is the hypothesis; entailment maps to pro, contradiction to con, neutral to none.
6. **Rerankers.** Greedy selection within the top 20 using the min-max normalized BM25 score, plus a bonus of 0.2 for a candidate whose NLI stance is under-represented among the results already picked (bonus rule); and an alternation rule (alternate rule).

## Reproducing the results

Python 3.11 or newer is assumed. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

**1. Corpus and index.** Download `argsme-1.0-cleaned.zip` from [Zenodo](https://doi.org/10.5281/zenodo.4139439) and unzip it into `data/argsme-1.0-cleaned/`. The `data/` and `indexes/` folders are not in the repository (the filtered corpus is about 700 MB).

```powershell
python src/convert.py data/argsme-1.0-cleaned/<corpus file>.json data/args_slim.jsonl
python src/length_stats.py data/args_slim.jsonl
python src/filter_corpus.py data/args_slim.jsonl data/args_filtered.jsonl 15
python src/build_index.py data/args_filtered.jsonl indexes/bm25_text text
python src/search.py indexes/bm25_text data/args_filtered.jsonl "Should abortion be legal?"
```

**2. Judgments.** The labeled sheets (`judgments/judging_sheet.csv` for q01 to q12, `judging_sheet_batch2.csv` for q13 to q20) and the blind second pass (`rejudge_batch1.csv`) are included. `src/export_pool.py` and `src/export_pool_batch2.py` created the blank sheets and the BM25 pools in `results/`; they refuse to overwrite labeled sheets.

**3. Stance scores.** The NLI scoring ran on a Google Colab GPU; the notebook is in `notebooks/`. It needs `transformers` and `torch`, which are not in `requirements.txt`. Its outputs are included: `results/nli_scores.csv` and `results/nli_scores_batch2.csv`.

**4. Evaluation.**

```powershell
python src/evaluate_baseline.py              # BM25 on the first 12 questions
python src/evaluate_reranker.py              # lambda sweep on the first 12 questions
python src/stance_accuracy.py                # NLI stance vs my labels, 20 questions
python src/self_agreement.py                 # kappa between first pass and blind re-judge
python src/robustness.py                     # label-noise checks (see --help for options)
python src/second_rule_and_significance.py   # second rule and paired tests
python src/alpha_ndcg.py                     # alpha-nDCG and paired tests
python src/alpha_ndcg_robustness.py          # alpha-nDCG under alternative labels
python src/failure_diagnostics.py            # why the reranker helped on some questions only
python src/failure_diagnostics2.py           # NLI's picture of each top 10 vs mine
python src/oracle_test.py                    # the reranker with my stance labels
```

Each script prints its table and writes a CSV to `results/`.

## Repository layout

```
src/            scripts (common.py holds shared helpers; metrics.py and rerank.py hold the metrics and the reranker)
judgments/      questions, claims, labeled sheets, blind second pass
results/        pools, NLI scores and every output table
notebooks/      Colab notebook that scored stance
```

## Limitations

- One annotator, 20 questions, one corpus. A paired test over 20 questions has little power; many questions tie, so a few changed questions decide each result.
- Labels were made from AI-assisted draft labels that I reviewed and corrected row by row (both batches), so they may be anchored to the suggestions. The only independent check is the blind re-judge of 48 rows.
- The written relevance rule was fixed after the first 12 questions were judged, so the two batches are not directly comparable on relevance; results are reported per batch as well as combined.
- Near-duplicate arguments remain in the corpus (only exact duplicates were removed) and get the same grade.
- The claim wording for each question is a design choice and affects stance labels.
- The alpha-nDCG ideal ordering is built greedily, and alpha-nDCG uses binary relevance.

## Data, models and licenses

- Arguments: [args.me corpus, version 1.0-cleaned](https://doi.org/10.5281/zenodo.4139439) by Yamen Ajjour, Henning Wachsmuth, Johannes Kiesel, Martin Potthast, Matthias Hagen and Benno Stein, licensed CC BY 4.0 (individual rights to the content still apply). The judged sheets in `judgments/` reproduce the text of about 400 arguments from it.
- Stance model: [MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli).
- Code in this repository is released under the MIT License (see `LICENSE`).