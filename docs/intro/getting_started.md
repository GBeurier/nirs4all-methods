# Getting started

Install a binding and fit a PLS model or transform a small spectrum. The current
source ABI is **{{ n4m_abi_version }}**. Installed packages report the ABI of the
library they actually load.

## Python

```bash
python -m pip install nirs4all-methods
```

```python
import numpy as np
from n4m.estimators.regression.latent import PLS

rng = np.random.default_rng(42)
X = rng.normal(size=(100, 8))
y = 2 * X[:, 3] - X[:, 6]
model = PLS(n_components=3).fit(X[:80], y[:80])
prediction = model.predict(X[80:])
print(prediction.shape)
```

The [Python binding guide](../bindings/python.md) describes the full roles and
the separately packaged slim `pls4all` compatibility subset.

## R

```r
install.packages("n4m", repos = c("https://gbeurier.r-universe.dev", getOption("repos")))
x1 <- seq_len(24)
x2 <- sin(x1)
df <- data.frame(x1, x2, y = 2 * x1 - x2)
fit <- n4m::pls(y ~ ., data = df[1:20, ], ncomp = 2)
predict(fit, newdata = df[21:24, ])
```

See the [R binding guide](../bindings/r.md) for a native source installation.

## MATLAB / Octave

Follow the [binding build guide](../bindings/matlab.md) to compile MEX and
add `bindings/matlab` to the MATLAB or Octave path.

```matlab
X = [1 2 3; 4 5 6];
Xt = n4m.snv_transform(X);
disp(Xt);
```

## JavaScript / WebAssembly

Install `@nirs4all/methods` and follow the
[JavaScript binding guide](../bindings/js.md) to load WASM, fit and predict
through the public package.

## Rust

The Rust `n4m` crate loads or links a compatible `libn4m`. For dynamic loading,
configure the library before creating a context.

```rust
n4m::configure_library("/absolute/path/to/libn4m.so.2")?;
let context = n4m::Context::new()?;
```

The [Rust binding guide](https://github.com/GBeurier/nirs4all-methods/tree/main/bindings/rust/n4m)
describes linked and dynamic installation, model fitting and state export.

## Fitted state and evidence

The [serialization contract](../architecture/serialization.md) describes native
model and estimator state. For a Methods member of a Core archive, follow the
[R2 artifact preflight](../native-default-r2.md).

Browse the [methods index](../methods/index.md) for algorithm details and public
operations. Review the [benchmark protocol](../benchmarks/methodology.md) for
the fit/evaluation scope and comparison rules.
