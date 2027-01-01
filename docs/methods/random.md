# `random` — uniform random search

**Role:** `optimization` · **kind:** `n4m_sampler_kind_t = N4M_SAMPLER_RANDOM`

Each active parameter starts with an independent draw. Linear axes use a uniform draw over the interval or grid. Categories and ordinal values have equal probabilities. A sorted tuple contains sorted uniform draws. The optimizer checks conditions and retries infeasible combinations.

For `log_float`, draw uniformly between the logarithms of the bounds and exponentiate. For `log_int`, use $\log(L-0.5)$ and $\log(H+0.5)$ for integer bounds $L,H$, then exponentiate and round. Both endpoints receive a full rounding interval.

Use random search as a baseline. Bergstra and Bengio (2012) compared it with grid search on their benchmark problems.

## Usage (C ABI)

```c
n4m_search_space_t* space = NULL;
n4m_search_space_create(&space);
n4m_search_space_add_int(space, "n_components", 1, 30, 1, /*log=*/0);
n4m_search_space_add_float(space, "alpha", 1e-4, 1e0, 0.0, /*log=*/1);

n4m_optimizer_options_t opts;
n4m_optimizer_options_init(&opts);          /* sampler=random, pruner=none */
opts.seed = 42;

n4m_optimizer_t* opt = NULL;
n4m_optimizer_create(ctx, space, &opts, &opt);
for (int i = 0; i < n_trials; ++i) {
    n4m_trial_t* t = NULL;
    n4m_optimizer_ask(opt, &t);
    int64_t nc; n4m_trial_get_int(t, "n_components", &nc);
    /* ... host evaluates, obtains `score` ... */
    int64_t id; n4m_trial_get_id(t, &id);
    n4m_optimizer_tell(opt, id, score);
}
n4m_trial_t* best; double best_score;
n4m_optimizer_best(opt, &best, &best_score);
```

## References

- Bergstra & Bengio, *Random Search for Hyper-Parameter Optimization*, JMLR 13 (2012), 281–305. [`bergstra2012random`](_finetuning_bibliography.bib)
