# Chiyun-RSI-Plus | InventoryBench | PR 4 rerun

**Team** Chiyun (炽云)  
**Overall** 0.6589822608392568 across 1,320 public instances and 64,200 integer decisions  
**Evaluation** [InventoryBench 1cc8ee3](https://github.com/TianyiPeng/InventoryBench/tree/1cc8ee3fefe33289851a8082aedd5855caea5442), including [PR 4](https://github.com/TianyiPeng/InventoryBench/pull/4).

Please use this run in place of our previous submission. We regenerated all decisions with the corrected simulator. Orders with infinite lead time stay in the reported in-transit total. We also reproduced all 64,200 decisions with an inference-only export using the official driver and confirmed the score with the unmodified upstream evaluator and an independent stock ledger.

## Scope and method

This is a **distribution-informed** entry on a public benchmark. Synthetic demand uses a mixture prior based on the published distributions and timing in [Baek et al., Appendix D](https://arxiv.org/pdf/2602.12631#page=30). We had seen public outcomes during earlier development. This rerun and the initial score decline prompted a change to how supply is estimated. The new candidates were compared on fresh simulations. This entry was frozen before its full benchmark run. We report the higher scoring of two separately frozen revisions, both evaluated on the public suite. The second scored 0.6589346169414332. These are public benchmark comparisons, with no claim of blind generalization.

For random supply, each decision uses known order quantities and the previous aggregate receipt. A small Bayesian filter keeps the possible combinations of pending orders from the three most recent releases. It allows for ambiguous receipts and assumes equal prior probability of delivery after one, two, three periods or never. The controller uses expected future receipts and the expected deliverable portion of the most recent order. It has no access to realized lead times, loss indicators, future demand, instance labels, item IDs, hidden seeds or other instances' outcomes. The retail controller uses an existing neural ensemble with this filter. The synthetic controller applies the same filter to the supply inputs of the frozen distribution-informed controller. The immediate and fixed-delay policies are unchanged. All methods use the benchmark horizons and use presence of product descriptions to distinguish retail and synthetic settings. There are no LLM calls during decision making.

| Group | Cases | Mean normalized reward | Mean fill |
|---|---:|---:|---:|
| Retail, immediate | 200 | 0.807279 | 0.888729 |
| Retail, fixed 4 | 200 | 0.475374 | 0.592377 |
| Retail, stochastic | 200 | 0.458546 | 0.570614 |
| Synthetic, immediate | 240 | 0.883551 | 0.952739 |
| Synthetic, fixed 4 | 240 | 0.745139 | 0.819803 |
| Synthetic, stochastic | 240 | 0.544713 | 0.677002 |

## Rescore

With populated benchmark CSVs in the upstream checkout, point the submission directory at the folder containing this file and results/.

```sh
python eval/evaluate_results.py --benchmark-dir benchmark --submission-dir /path/to/Chiyun-RSI-Plus
```

The archive contains order decisions, scores and this method note. No raw retail data are included.
