# `ternary` — unimodal integer search

**Role:** `optimization` · **kind:** `n4m_sampler_kind_t = N4M_SAMPLER_TERNARY`

The sampler probes the endpoints and midpoint of an integer grid. It then bisects the larger gap next to the best completed value. If that point is taken, it searches outwards for an unused value. Once the grid is exhausted it repeats the best value.

A common use is choosing the number of PLS components. Cross-validated RMSE often has a single minimum. With several local minima, a limited trial budget can miss the best one.

The sampler tunes the **first integer parameter** in the search space; any other parameters are drawn uniformly at random by the base sampler. If the space has no integer parameter, it degrades to pure random search.

## Usage (C ABI)

```c
n4m_search_space_t* space = NULL;
n4m_search_space_create(&space);
n4m_search_space_add_int(space, "n_components", 1, 30, 1, /*log=*/0);

n4m_optimizer_options_t opts;
n4m_optimizer_options_init(&opts);
opts.sampler = N4M_SAMPLER_TERNARY;
/* ... ask/tell loop as for `random` ... */
```
