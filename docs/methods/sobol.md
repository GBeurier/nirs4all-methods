# `sobol` — Sobol low-discrepancy sequence

**Role:** `optimization` · **kind:** `n4m_sampler_kind_t = N4M_SAMPLER_SOBOL`

The unscrambled Sobol sequence assigns one coordinate to each parameter in declaration order. It uses Joe–Kuo direction numbers. The seed has no effect on the Sobol coordinates. The first point is zero on every such axis, giving the lower numeric bounds or the first choices. Use a power of two trials to preserve the balance of the sequence before rounding and bucketing.

The direction table covers the first `kSobolMaxDim = 52` parameters. Numeric,
categorical and ordinal axes in that prefix consume their ordered Sobol
coordinate, including axes that are later deactivated by a condition. Axes after
the 52nd use the base uniform RNG. A `sorted_tuple` occupies its ordered axis
position but its components are generated independently by the base RNG; they
are not Sobol coordinates. After `2^30` Sobol points, all axes use the base RNG.

Conditional activation is supported. Search spaces containing a hard
`mutex_group`, `requires` or `exclude` constraint are rejected at
`n4m_optimizer_create` with `N4M_ERR_UNSUPPORTED`; there is no deterministic
retry or fitness fallback. A hard constraint that references a `sorted_tuple`
root is rejected for every sampler.

## Python example

```python
from n4m.model_selection.optimizer import Optimizer, Sampler, SearchSpace

space = SearchSpace().add_float("x", 0.0, 1.0)
with Optimizer(space, sampler=Sampler.SOBOL) as opt:
    for _ in range(32):
        trial = opt.ask()
        x = trial.get_float("x")
        opt.tell(trial.id, (x - 0.4) ** 2)
```

## Usage (C ABI)

```c
n4m_optimizer_options_t opts;
n4m_optimizer_options_init(&opts);
opts.sampler = N4M_SAMPLER_SOBOL;
```

## References

- Sobol, *On the distribution of points in a cube and the approximate evaluation
  of integrals*, USSR Comp. Math. and Math. Phys. 7 (1967), 86–112.
  [`sobol1967distribution`](_finetuning_bibliography.bib)
- Joe & Kuo, *Constructing Sobol sequences with better two-dimensional
  projections*, SIAM J. Sci. Comput. 30 (2008), 2635–2654.
  [`joe2008sobol`](_finetuning_bibliography.bib)
