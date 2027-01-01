# `median` — median stopping rule (pruner)

**Role:** `optimization` · **kind:** `n4m_pruner_kind_t = N4M_PRUNER_MEDIAN`

Report comparable scores at the same step, for example after the same number of epochs. The pruner compares the latest score with the median of **all other trials** that reported at this step. Running and pruned trials count. For an even count it averages the two middle scores.

Pruning starts once `n_startup_trials` peers have reported at that step (default 10). Only a strictly worse score stops the trial. Trials stopped earlier cannot contribute at later steps, so later medians favour survivors.

## Usage (C ABI)

```c
n4m_optimizer_options_t opts;
n4m_optimizer_options_init(&opts);
opts.pruner = N4M_PRUNER_MEDIAN;
opts.n_startup_trials = 5;   // don't prune until 5 peers have reported at a step
/* per trial, per rung: */
int32_t prune = 0;
n4m_optimizer_tell_intermediate(opt, trial_id, step, rung_score, &prune);
if (prune) { /* stop early; report tell_result(..., N4M_TRIAL_PRUNED, ...) */ }
```

## Comparison with other stopping rules

Vizier (Golovin et al., 2017) compares the best score so far with the median of running averages from completed trials. Optuna 5.1.0 also uses the best score so far in `MedianPruner`.

## References

- Golovin, Solnik, Moitra, Kochanski, Karro & Sculley, *Google Vizier: A Service for Black-Box Optimization*, KDD (2017). [`golovin2017vizier`](_finetuning_bibliography.bib)
