# R binding

The current R package is
[`bindings/r/n4m`](https://github.com/GBeurier/nirs4all-methods/tree/main/bindings/r/n4m),
package name `n4m`. It builds against the same ABI-2 `libn4m` engine
as the other bindings. The separately released `pls4all` R package is
the slim PLS compatibility subset.

Install the released package from R-universe:

```r
install.packages("n4m", repos = c("https://gbeurier.r-universe.dev", getOption("repos")))
```

From a copy of the repository, install the package directory instead:

```r
install.packages("bindings/r/n4m", repos = NULL, type = "source")
library(n4m)
n4m_abi_version()
```

The package exports direct method-result fits such as `gpr_pls_fit`,
`sparse_simpls_fit`, `pls_diagnostics`, and `approximate_press`; selectors
such as `cars_select` and `bipls_select`; and formula-facing PLS helpers such
as `pls` and `pcr`. R source signatures are the authority for optional and
required arguments. Generated method pages show a current R symbol only when
it was found in this package's `NAMESPACE` and `R/` source.

```r
library(n4m)
X <- matrix(rnorm(200), nrow = 20)
split <- kennard_stone_split(X)
X_snv <- snv_transform(X)
```

A generic procedure runs with `n4m_run()`, which returns its outputs as
doubles. `n4m_run_typed()` returns the same outputs in native order with
their native kind: double matrices with their native shape, scalars without
`dim`, int32 vectors as integers and int64 vectors as exact decimal text.
`n4m_version()`, `n4m_abi_version()` and `n4m_git_revision()` identify the
loaded library.

```r
typed <- n4m_run_typed(n4m_finite_column_quantiles(probabilities = 0.5), X)
typed$finite_counts$kind   # "int64_vector"
typed$finite_counts$value  # one decimal string per column
```

Some catalog methods are exposed through R even when the full Python role
package has no wrapper. Conversely, a catalog entry without an R symbol has no
invented R call: use its linked C ABI surface or a binding that exports it.
