# FlowStock

**Author** RadarAI  
**Method** Statistical inventory control developed with AI assistance. There are no LLM calls during simulation.

FlowStock combines a demand forecast with a model of shipments that might still arrive. A fresh policy starts each episode from the five initial observations. It updates the forecast only after each demand becomes observable. The order is a nonnegative integer. The policy has no access to test files, realized lead times, other episodes, or future demands.

## Forecasts

For synthetic dates, the forecast is a Bayesian mixture over the 40 public patterns in [Baek et al., Appendix D](https://arxiv.org/html/2602.12631v2). Each observation updates the weights, including the five training observations. The likelihood is an approximation using normal or uniform densities. The identities of the patterns and their realizations remain unknown to the policy. A fixed Sobol design draws 512 joint paths from this mixture, with conditional updates for the autoregressive components.

For retail dates, two exponentially smoothed demand levels estimate the trend. The forecast blends those levels with the latest observation and models uncertainty with correlated lognormal draws. A simple calendar multiplier models Black Friday, Christmas and a monthly payday near the 25th. This last feature is a modeling assumption. Calendar effects are removed before updating the levels and restored in the forecast. The first historical date anchors the calendar.

## Decisions

For delivery in the current period, the order raises stock toward a cost-dependent demand quantile. With a four-period delay, projected inventory on each path includes known outstanding orders and lost sales. The policy uses a lower residual-demand quantile when holding is expensive. On synthetic tasks it blends this estimate with the difference between the demand quantile and mean projected inventory, with a cap and a correction near the horizon.

For stochastic delivery, the policy tracks a distribution over undelivered quantities by age. An order may arrive after one, two or three periods, or be lost. The filter conditions on the observed aggregate arrivals, including cases where several orders have the same size. A seven-period simulation evaluates candidate orders using common demand and delivery scenarios. Future simulated decisions follow a capped order-up-to rule. The chosen order receives a cost-dependent correction for the short simulation horizon. No order is placed if it cannot arrive during the episode.

## Evaluation

The reported result is a development-set score. Aggregate evaluations on the public benchmark, including by lead time and cost class, informed the forecast, safety-stock parameters and variant selection. These results do not measure generalization to new trajectories.

| Trajectory | Immediate | Four periods | Stochastic |
|---|---:|---:|---:|
| Retail | 0.820718 | 0.471751 | 0.472114 |
| Synthetic | 0.885732 | 0.742572 | 0.546180 |

The official evaluator returned **0.6627217712941436** over 1,320 instances and 64,200 orders. All decisions matched a fresh replay. As an information-flow check we replaced demand and actual lead time from a selected period onward in a private copy of every simulation. All 29,436 decisions up to and including the first changed period matched the original decisions. The check does not establish performance on new data.

## Reproduction

Use an [InventoryBench checkout](https://github.com/TianyiPeng/InventoryBench/tree/788941f8618c8bbb27873c6b7848e41292dff8cc) with Git LFS objects materialized. The tested environment was Python 3.11.12, NumPy 2.4.2, SciPy 1.17.1 and pandas 3.0.1. Use an empty destination path that does not exist yet. From this directory, run

```sh
python3 -B run.py /path/to/InventoryBench ../FlowStock-replay
```

The runner uses the official policy interface, simulation and evaluator. The submitted decisions in `results/` can also be scored directly with the evaluation command in the [official guide](https://github.com/TianyiPeng/InventoryBench/blob/788941f8618c8bbb27873c6b7848e41292dff8cc/eval/README.md). The policy and runner contain the full original implementation.
