# DeepSeek V4 Pro (write-once program)

**Normalized reward: 0.6375 across all 1,320 InventoryBench instances.**

Authors: Hanyue Shen, Xinling Liao, Yi'ou Yu, William Eiers (YH Intelligence Technology).

DeepSeek V4 Pro writes ordering programs once, at design time. A machine fits their parameters on self-generated development data. The frozen programs then make every ordering decision with zero LLM calls during evaluation.

| Category | Instances | Score |
|---|---:|---:|
| Real / lead time 0 | 200 | 0.8048 |
| Real / lead time 4 | 200 | 0.4389 |
| Real / stochastic lead time | 200 | 0.4762 |
| Synthetic / lead time 0 | 240 | 0.8720 |
| Synthetic / lead time 4 | 240 | 0.6896 |
| Synthetic / stochastic lead time | 240 | 0.5116 |
| **Overall** | **1,320** | **0.6375** |

The full-precision overall score is `0.6375357886019859`. It is the mean normalized reward over instances, as computed by `eval/evaluate_results.py`.

The programs use the official policy interface and observed inventory history. They receive promised lead time at initialization; actual lead times and future demand are unavailable to the programs. Development used public benchmark training context and was informed by earlier benchmark evaluations, including first-generation category scores. Benchmark test demand and lead-time values were excluded from this entry's fitting and selection. The entry was frozen before its scored pass and was not refitted or reselected afterward.

The method draws on ideas from [SabreAgent (Liu et al., arXiv:2609.19760)](https://arxiv.org/abs/2609.19760). All model calls occur at design time.

**Lost-order accounting.** These results use the official `eval/run_baseline_policy.py` harness, which excludes lost orders from `in_transit_total`. The environment used for the published rows retains them. The OR capped base-stock policy scores 0.5208 under the submission harness versus 0.4447 under the published-row accounting; the difference is confined to the stochastic categories. This entry uses the submission-harness accounting.

The submission contains all 1,320 order-decision CSVs in `results/`, the evaluator summary in `scores.json`, and frozen-artifact identifiers in `ARTIFACT_HASHES.json`. The hashes identify the retained entry and bind this result package to it. The original freeze hash and the portable entry hashes are listed separately because the portable copy uses relative program paths.

To rescore the submitted decisions, run this from the repository root with NumPy, pandas, and the benchmark CSVs materialized from Git LFS:

```bash
python eval/evaluate_results.py --submission-dir "results/DeepSeek V4 Pro (write-once program)"
```
