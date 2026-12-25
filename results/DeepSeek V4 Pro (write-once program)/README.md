# DeepSeek V4 Pro (write-once program)

**Overall Score**: 0.6375 (all 1,320 instances)

Authors: Hanyue Shen, Xinling Liao, Yi'ou Yu (YH Intelligence Technology); William Eiers (Stevens Institute of Technology).

DeepSeek V4 Pro writes ordering programs once, at design time. A machine fits their parameters on separately built development data. The programs then make every ordering decision with zero LLM calls during evaluation.

| Category | Instances | Score |
|---|---:|---:|
| Real / lead time 0 | 200 | 0.8048 |
| Real / lead time 4 | 200 | 0.4389 |
| Real / stochastic lead time | 200 | 0.4590 |
| Synthetic / lead time 0 | 240 | 0.8720 |
| Synthetic / lead time 4 | 240 | 0.6896 |
| Synthetic / stochastic lead time | 240 | 0.5255 |
| **Overall** | **1,320** | **0.6375** |

The full-precision overall score is `0.637460408355446`. It is the mean normalized reward over instances, as computed by `eval/evaluate_results.py`.

The programs use the official policy interface. In each period they see the current inventory state, the observed demand and arrival history, the costs, and the promised lead time.

The method draws on ideas from [SabreAgent (Liu et al., arXiv:2609.19760)](https://arxiv.org/abs/2609.19760). All model calls occur at design time.

**Lost orders.** The results use the updated `eval/run_baseline_policy.py` harness (#4), which keeps lost orders in `in_transit_total`, as in the environment behind the published rows. The programs for the two stochastic lead-time categories are written and fitted for this accounting and infer lost orders from their own order and arrival records.

The folder contains all 1,320 order-decision CSVs in `results/`, the evaluator summary in `scores.json`, and SHA-256 checksums in `ARTIFACT_HASHES.json`.

To rescore the submitted decisions, run this from the repository root with NumPy, pandas, and the benchmark CSVs materialized from Git LFS:

```bash
python eval/evaluate_results.py --submission-dir "results/DeepSeek V4 Pro (write-once program)"
```
