# `asha` — asynchronous successive halving (pruner)

**Role:** `optimization` · **kind:** `n4m_pruner_kind_t = N4M_PRUNER_ASHA`

Every reported step is a rung. Report only at the resource levels where you want pruning, for example after 1, 3, 9 and 27 epochs. Reporting every epoch applies the test every epoch. Early scores should predict the final ranking.

Let $n$ count all reports at the rung, including the current trial. With reduction factor $r$ (default 3), pruning starts at $n \ge r$. The trial stops if at least $\lfloor n/r\rfloor$ scores are strictly better. Ties at the cutoff survive. Each decision is immediate. A stopped trial cannot resume.

## Usage (C ABI)

```c
n4m_optimizer_options_t opts;
n4m_optimizer_options_init(&opts);
opts.pruner = N4M_PRUNER_ASHA;
/* per trial, per rung: */
int32_t prune = 0;
n4m_optimizer_tell_intermediate(opt, trial_id, rung, rung_score, &prune);
```

## References

- Jamieson & Talwalkar, *Non-stochastic Best Arm Identification and HPO*, AISTATS (2016); Karnin, Koren & Somekh, *Almost Optimal Exploration in Multi-Armed Bandits*, ICML (2013). Li et al., *A System for Massively Parallel Hyperparameter Tuning*, MLSys (2020).
