# `tpe` — Tree-structured Parzen Estimator (sampler)

**Role:** `optimization` · **kind:** `n4m_sampler_kind_t = N4M_SAMPLER_TPE`

For each active parameter, TPE ranks the completed trials by score. The best quarter (rounded up) defines a density $l$ and the remaining trials define $g$.

- For numeric values, map the range to the unit interval, using logarithms for log scales. Each density mixes one Gaussian per observation with a Gaussian prior of mean 0.5 and standard deviation 1. All components have equal weight and are truncated to the interval. Each observation uses the larger gap to its adjacent centres or boundaries as its standard deviation, with a floor of $1/\min(100,m+1)$ for $m$ observations in that density. Draw 24 candidates from $l$ and keep the largest $l/g$.
- For categorical and ordinal values, add one to each count in each group. Sample a choice with probability proportional to the ratio of the two relative frequencies.

TPE handles **mixed and conditional** spaces per axis: only completed, scored trials in which an axis was active enter that axis's history. Conditional activation, scalar forced values, `ask_batch` and scalar warm-start use the base optimizer behavior. TPE activates only once at least `max(n_startup_trials, 2)` usable trials exist for an axis and uses a uniform draw before that.

Hard `mutex_group`, `requires` and `exclude` constraints are supported through the base retry loop (at most 200 complete candidate draws); failure to find a feasible candidate returns an error rather than a constraint-violating trial. A `sorted_tuple` is sampled independently by the base RNG and is **not** modelled by TPE or forceable through one scalar `enqueue()` value. Hard constraints that reference the tuple root are rejected for every sampler. Constant-liar batching is not implemented: any `liar` other than `none` returns `N4M_ERR_NOT_IMPLEMENTED` at creation, so a batch uses only the completed history available at each `ask()`.

> Stepped / integer axes are modelled in continuous unit space and snapped by `numeric_from_unit` at decode time (a minor `l/g` approximation on the grid); the decoded value is always on-grid.

## Usage (C ABI)

```c
n4m_optimizer_options_t opts;
n4m_optimizer_options_init(&opts);
opts.sampler = N4M_SAMPLER_TPE;
opts.n_startup_trials = 15;   // explicit override; options_init() defaults to 10
```

## References

- Bergstra, Bardenet, Bengio & Kégl, *Algorithms for Hyper-Parameter Optimization*, NeurIPS (2011); Bergstra, Yamins & Cox, *Making a Science of Model Search*, ICML (2013).
