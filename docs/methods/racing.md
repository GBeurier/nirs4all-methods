# `racing` — Hoeffding racing (pruner)

**Role:** `optimization` · **kind:** `n4m_pruner_kind_t = N4M_PRUNER_RACING`

Report one score per fold. Racing compares the current mean with the best peer mean among trials with at least two observations each. For $n$ scores the half-width is $R\sqrt{\ln(2/\delta)/(2n)}$, where $R$ is the observed range across all trials and $\delta=0.05$. A trial stops only if its optimistic bound is worse than the peer's pessimistic bound.

With equal counts the intervals can separate only for $n>2\ln(40)\approx7.38$. At eight folds the means must differ by nearly the entire range. Five or seven folds per trial cannot trigger pruning. Use repeated cross-validation. Estimating the range and testing after each fold preclude a guaranteed 5% error rate.

## Usage (C ABI)

```c
n4m_optimizer_options_t opts;
n4m_optimizer_options_init(&opts);
opts.pruner = N4M_PRUNER_RACING;
/* report one fold score per step: */
int32_t prune = 0;
n4m_optimizer_tell_intermediate(opt, trial_id, fold_index, fold_score, &prune);
```

## References

- Maron & Moore, *Hoeffding Races*, NeurIPS (1993); Mnih, Szepesvári & Audibert, *Empirical Bernstein Stopping*, ICML (2008).
