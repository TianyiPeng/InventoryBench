# Rollout Projection (OR)

**Overall Score**: 0.6322 (0.6322021632 with `eval/evaluate_results.py`, all 1,320 instances, harness of `main` at 1cc8ee3)

A causal, non-LLM controller. Each period it fits an online forecast mixture to the demand observed so far,
keeps a belief over the orders that may still arrive, and picks an order by simulating
capped base-stock candidates over a 16-period horizon with 128 sampled demand/supply futures.

## What changed since the first version

The first version scored 0.6330 on the harness before fix #4. That harness removed lost orders from
`in_transit_total`, and the policy used this to tell at once which orders were lost. With #4 lost orders stay in
the total, so the stochastic branch was changed:

- It no longer uses `in_transit_total`. It learns only from its own orders and the arrivals.
- The first order in the rollout uses the expected units still to arrive. Later simulated orders use the open
  orders of their own path.

No setting was tuned for this change. The 880 results with fixed lead times (0 and 4) are identical to the first version.
The description of lead time 4 below is also corrected: that branch never used the rollout.

## Approach

- **Forecasts:** a bank of raw- and log-space level/trend/seasonal models with shared level uncertainty,
  weighted by online likelihood, plus causal category/calendar priors from the product description and dates.
- **Supply:** actual lead times and losses are never observed. For `lead_time_stochastic` the policy assumes the
  documented law: each order arrives after 1, 2 or 3 periods or never, 1/4 each. Under that law it keeps the exact
  posterior over the units still to arrive, given its past orders and the arrivals.
- **Decision:** for lead time 0, a deterministic quadrature of the forecast mixture gives the order. For lead time 4,
  the order comes from sampled forecasts and the known open orders. For stochastic lead times, capped base-stock
  candidates are scored by Monte Carlo rollout (common random numbers, 128 paths, horizon 16) and their first orders
  are averaged with weights that favour the best candidates. A Numba kernel runs the rollout.
- No LLM, no file or network access, no future demand or hidden lead times at decision time.

Several components are independent implementations inspired by
[SabreAgent](https://arxiv.org/abs/2609.19760) (forecast bank, surplus clearance, capped-policy search).
This is not the SabreAgent authors' code.

## Results

| Cell | First version (harness before #4) | This version (harness with #4) |
|---|---:|---:|
| real / L=0 | 0.7950 | 0.7950 |
| real / L=4 | 0.4401 | 0.4401 |
| real / stochastic | 0.4710 | 0.4555 |
| synthetic / L=0 | 0.8675 | 0.8675 |
| synthetic / L=4 | 0.6773 | 0.6773 |
| synthetic / stochastic | 0.5150 | 0.5235 |
| **overall** | **0.6330** | **0.6322** |

The first version of this file compared the score with SabreAgent's 0.6311. That comparison is removed: the
SabreAgent paper uses the accounting in which lost orders leave the in-transit total (its Proposition 9), so its
stochastic cells and overall score are not like for like with the new ones here.

## Reproduce

```bash
git lfs pull
pip install -r "results/Rollout Projection (OR)/requirements.txt"
python "results/Rollout Projection (OR)/run.py" --output-dir my_run
python eval/evaluate_results.py --submission-dir my_run
```

`run.py` only swaps `ExamplePolicy` for `InventoryBenchPolicy` and calls the unmodified
`eval/run_baseline_policy.py`. It needs the harness with fix #4. The policy is deterministic (fixed seeds); a rerun
reproduces every order in `results/` exactly. Runtime is about 4 to 7 minutes on one CPU core.

## Limitations (please read)

- **Not a blind test.** The policy was developed over many iterations on these same 1,320 public instances.
  The 128 rollout paths (chosen over 16/32/64) were selected on freshly generated cases only,
  but earlier design choices were informed by benchmark scores. Treat 0.6322 as a development-set result.
- **Simulated losses are known too early.** Inside the rollout, a simulated future loss is treated as known at once.
  In the real harness it is not revealed. So later simulated orders are better informed than real ones.
- **The supply law is assumed, not learned.** The belief and the rollout always use 1/4 each for 1, 2, 3 periods and
  never. They would be wrong under another loss rate.
- **Small effect of the path count.** Measured again on the new harness, 128 paths score 0.6322 and 32 paths 0.6318
  on the benchmark.
- **Generated-case checks are from the first version and were not repeated.** On the old harness, going from 32 to 128
  paths changed the score by -0.0004 on 288 fresh generated cases (paired 95% bootstrap [-0.0026, +0.0016]). With
  simulated supply survival of 0.50 / 0.75 / 0.95 the change was +0.0076 / -0.0004 / -0.0015. The new stochastic
  branch has not been tested on fresh cases.
- **Input-type sensitivity.** Orders can differ when equal-valued demands are passed as `int` versus `float`
  in `initial_samples`. The scores above use the stock runner, which passes the CSV values as read by pandas.
  A variant that converts all demand inputs to float scores 0.6320 overall (measured again on the new harness;
  0.63283 in the first version).
- Requires `numba`, which is not in the project dependencies.
