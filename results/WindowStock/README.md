# WindowStock

Yihao WANG

WindowStock is an online order policy for the public [InventoryBench](https://github.com/TianyiPeng/InventoryBench) suite. Six small controllers cover two demand settings and three delivery mechanisms. The policy averages the order proposals of three independently fitted networks, then rounds once to a nonnegative integer.

## Decision process

The controller combines a projected inventory rule with a learned adjustment. A differentiable simulator propagates inventory, sales and holding costs over entire episodes. Training maximizes a surrogate for normalized net reward on fresh simulations. A small unclipped reward term preserves gradients in low-margin episodes. The model weights contain no released sales histories.

- For synthetic demand, a sequential Bayesian filter starts with equal prior mass on the 40 public variants in [Baek et al., Appendix D](https://arxiv.org/html/2602.12631v1). It updates after observing past demand and projects means and uncertainties seven periods ahead. The family and variant IDs are unavailable to the controller.
- For retail demand, short and medium moving levels, growth, volatility, broad product categories and calendar effects define the forecast features. Generic seasonal assumptions are deliberately weak. Simulated retail training paths combine switching levels, drift, seasonal variation, promotions and count noise.
- For immediate supply, the baseline orders toward a demand quantile. For a four-period delay it projects the inventory left after receiving known pipeline orders. For random supply it estimates outstanding amounts by order age, treating never-delivered units as lost.
- In random-delivery simulation, continuous order sizes allow the training approximation to track which recent orders remain unresolved. During inference the policy uses aggregate receipts only. A discrete filter keeps all compatible unresolved-order combinations, including ambiguities when equal orders arrive. After a new order, the conditional delivery chances at ages one, two and three are 1/4, 1/3 and 1/2.

The published demand prior and receipt-filter approach were motivated by the [paper](https://arxiv.org/abs/2602.12631) and the public [Chiyun-RSI-Plus submission](https://github.com/TianyiPeng/InventoryBench/tree/788941f8618c8bbb27873c6b7848e41292dff8cc/results/Chiyun-RSI-Plus). This implementation uses its own simulation and controllers. Development reviewed published aggregate scores, method descriptions and summary statistics of the five-week training histories. The order policy receives the allowed initial context and per-period observations. It uses product-description availability to choose the demand setting. It does not use item identifiers, file paths, realized lead times, hidden benchmark seeds, future demand or other instances' outcomes.

## Reproduction

Use an InventoryBench checkout at [788941f](https://github.com/TianyiPeng/InventoryBench/tree/788941f8618c8bbb27873c6b7848e41292dff8cc) with its Git LFS benchmark CSVs populated. From the checkout root, the following commands assume this folder is at `results/WindowStock` and write to a new `WindowStock` directory.

```sh
python -m pip install numpy==2.4.6 scipy==1.17.1 pandas==3.1.2
python results/WindowStock/run.py
python results/WindowStock/replay.py
```

The first command after dependency setup supplies the policy class to the unmodified public driver and invokes the public evaluator. The second independently replays the actions, reconstructs inventory from the delivery stream, and reconciles all six batch scores and service levels with the official summary. To rescore the supplied tables alone, run `python eval/evaluate_results.py --submission-dir results/WindowStock`.

For optional retraining, install `torch==2.13.0`, move to a separate copy of this submission directory and run the following command. This generates independent worlds from the implementation in `worlds.py` and replaces the local controller files. Floating point differences between hosts may affect rounding.

```sh
python learn.py --steps 1000 --batch 256 --size 24576 --val 3072 --seeds 113 211 701
```

The synthetic prior is benchmark-specific. The external retail assumptions and horizon lengths also limit transfer. Performance on this public suite does not establish performance on unseen retail data.
