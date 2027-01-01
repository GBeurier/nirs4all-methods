# `hyperband` — Hyperband bracketed successive halving (pruner)

**Role:** `optimization` · **kind:** `n4m_pruner_kind_t = N4M_PRUNER_HYPERBAND`

Hyperband checks a trial when `step + 1` is a power of the reduction factor $\eta$ (default 3) up to `max_resource` $R>0$. For epochs 1, 3, 9 and 27, report steps 0, 2, 8 and 26. Use a resource for which early scores predict the final ranking.

Trials enter brackets in turn, from 0 to $s_{\max}=\lfloor\log_\eta R\rfloor$. Bracket $s$ skips pruning below rung $s$. Bracket 0 can prune from the first rung. Bracket $s_{\max}$ reaches the top rung before any decision. Li et al. (2018) number the brackets in reverse and give more trials to the most aggressive bracket. Here each complete cycle gives one trial to each bracket.

Only reports in the same bracket at the same rung count. Once $n\ge\eta$ trials have reported, including the current trial, it stops if at least $\lfloor n/\eta\rfloor$ scores are strictly better.

## Usage (C ABI)

```c
n4m_optimizer_options_t opts;
n4m_optimizer_options_init(&opts);
opts.pruner           = N4M_PRUNER_HYPERBAND;
opts.reduction_factor = 3;   /* eta */
opts.max_resource     = 27;  /* top rung R — REQUIRED (> 0) */
/* per trial, per rung: */
int32_t prune = 0;
n4m_optimizer_tell_intermediate(opt, trial_id, rung, rung_score, &prune);
```

## References

- Li, Jamieson, DeSalvo, Rostamizadeh & Talwalkar, *Hyperband: A Novel
  Bandit-Based Approach to Hyperparameter Optimization*, JMLR 18 (2018), 1–52.
  [`li2018hyperband`](_finetuning_bibliography.bib)
- Li et al., *A System for Massively Parallel Hyperparameter Tuning* (ASHA),
  MLSys (2020).
