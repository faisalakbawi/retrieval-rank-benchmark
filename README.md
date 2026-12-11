# Retrieval rank benchmark

Compare two search or RAG retrieval runs on the same judged queries. This dependency-free Python CLI reports Recall@k, MRR@k, and nDCG@k, plus candidate-minus-baseline deltas, paired bootstrap intervals, and the IDs of queries with worse nDCG.

```sh
python rankbench.py examples/runs.json --k 2
python -m unittest discover -s tests -v
```

Input is a JSON object with `qrels` (query ID to document grades from 0 to 4) and two ranked runs, `baseline` and `candidate` (query ID to an ordered list of document IDs). Query IDs must match across all three maps; use `[]` for no results. Unjudged documents count as grade zero. Grades above zero are relevant for recall and reciprocal rank. Queries with no positive grades contribute zero. nDCG uses gain `2**grade - 1` with logarithmic discount.

Resampling uses the per-query paired deltas, so each draw keeps the baseline and candidate outcomes for that query together. The report takes the 2.5th and 97.5th percentiles of the resampled mean deltas with a fixed seed. This assumes queries are independent sampling units; related queries or sparse judgments can make the interval misleading.

## Example result

In the included synthetic 12-query fixture, average nDCG@2 rose from 0.638 to 0.771 (+0.133), but the approximate 95% bootstrap interval runs from -0.241 to +0.507. Five queries improved, three regressed, and four stayed the same. The mean looks better, but this example is inconclusive. The fixture demonstrates the reporting, not a benchmark of any real retriever.

Built with AI assistance.
