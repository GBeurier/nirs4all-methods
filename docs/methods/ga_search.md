# `ga` — genetic algorithm (sampler)

**Role:** `optimization` · **kind:** `n4m_sampler_kind_t = N4M_SAMPLER_GA`

The genetic algorithm keeps a population of 16 vectors in the unit cube. Each parent wins a tournament between two random members. Each coordinate comes from either parent with equal probability. With probability 0.15 per coordinate, the algorithm adds Gaussian noise with standard deviation 0.15 in unit space and clips the result to the range. The best member survives unchanged. Failed and pruned trials receive the worst fitness.

**Synchronous evolution:** the population evolves only once its whole generation is resolved (`liar = none`). `ask_batch` therefore returns a *partial* batch at a generation boundary — finish the current generation before asking further. Any non-`none` liar value is rejected at optimizer creation with `N4M_ERR_NOT_IMPLEMENTED`. Warm-start (`n4m_optimizer_enqueue`) is **not supported** for population samplers (a forced candidate cannot be inverse-encoded into the genome) and returns `N4M_ERR_UNSUPPORTED`.

GA is intended for **combinatorial / rugged** search surfaces such as mixed categorical+numeric spaces. Conditional activation is applied after candidate decoding. The genome contains one unit coordinate per declared axis, but the coordinate for a `sorted_tuple` is unused; tuple components are sampled independently by the base RNG. Search spaces containing hard `mutex_group`, `requires` or `exclude` constraints are rejected by `n4m_optimizer_create` with `N4M_ERR_UNSUPPORTED`; GA never delegates infeasibility to a host fitness penalty. Hard constraints that reference a tuple root are rejected for every sampler.

This sampler tunes hyperparameters. Wavelength selection uses a separate genetic algorithm.

## Usage (C ABI)

```c
n4m_optimizer_options_t opts;
n4m_optimizer_options_init(&opts);
opts.sampler = N4M_SAMPLER_GA;
opts.seed = 42;
/* standard ask/tell loop; run enough trials for several generations */
```

## Method description

No single publication has been verified for this combination of operators and settings.
