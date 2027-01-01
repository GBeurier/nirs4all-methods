# `lhs` — Latin Hypercube sampling

**Role:** `optimization` · **kind:** `n4m_sampler_kind_t = N4M_SAMPLER_LHS`

Set `n_startup_trials` to the planned number of trials $N$. With the default of 10, all trials after the tenth use random sampling.

For each numeric axis, the sampler randomly orders $N$ equal intervals in unit space and draws once inside each interval. This balances each axis separately before rounding. Joint coverage can still be uneven. Categories, ordinal values and sorted tuples use random sampling throughout.

## Usage (C ABI)

```c
n4m_optimizer_options_t opts;
n4m_optimizer_options_init(&opts);
opts.sampler = N4M_SAMPLER_LHS;
opts.n_startup_trials = 20;   // the stratified batch size
```

## References

- McKay, Beckman & Conover, *A Comparison of Three Methods for Selecting Values of Input Variables…*, Technometrics 21 (1979), 239–245. [`mckay1979lhs`](_finetuning_bibliography.bib)
