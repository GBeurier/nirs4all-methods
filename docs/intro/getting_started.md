# Get started

This page takes you from installation to a first calibration on spectra. Pick
your language, install the package, then follow the worked example.

## Install for your language

| Language | Install |
|---|---|
| Python | `python -m pip install nirs4all-methods` |
| R | `install.packages("n4m", repos = c("https://gbeurier.r-universe.dev", getOption("repos")))` |
| MATLAB or GNU Octave | compile the functions with the [MATLAB and Octave guide](../bindings/matlab.md) |
| JavaScript (browser) | `npm install @nirs4all/methods`, then follow the [JavaScript guide](../bindings/js.md) |
| Rust | `cargo add n4m@0.8`, then follow the [Rust guide](https://github.com/GBeurier/nirs4all-methods/tree/main/bindings/rust/n4m) |

The bindings share a native core. The commands above use the versions
available from each registry. [What is new](whats_new.md) describes the
1.11 release and version 0.8 of the Rust crate.

## A first calibration on spectra (Python)

The example predicts water content from near-infrared spectra. It follows the
usual chemometric sequence: load the spectra, correct scatter, take a
derivative, split calibration and validation samples, fit a PLS model and
check its predictions.

**Load the spectra.** Spectra are a matrix with one row per sample and one
column per wavelength. With your own data you would read a file, for example
`spectra = np.loadtxt("spectra.csv", delimiter=",")`. Here we simulate 80
spectra between 1100 and 2500 nm: a fixed band at 1700 nm, a water band at
1940 nm whose height follows the water content (in percent), and the multiplicative and
additive scatter effects seen in real diffuse reflectance.

```python
import numpy as np

rng = np.random.default_rng(0)
wavelengths = np.linspace(1100, 2500, 300)
water = rng.uniform(5, 15, size=80)
matrix_band = np.exp(-0.5 * ((wavelengths - 1700) / 60) ** 2)
water_band = np.exp(-0.5 * ((wavelengths - 1940) / 40) ** 2)
pure = 0.3 + 0.4 * matrix_band + 0.03 * water[:, None] * water_band
scatter = rng.uniform(0.8, 1.2, size=(80, 1))
offset = rng.normal(0, 0.05, size=(80, 1))
spectra = scatter * pure + offset + rng.normal(0, 5e-4, size=(80, 300))
```

**Preprocess.** Standard normal variate (SNV) centres and scales each
spectrum. This removes a constant offset and a positive multiplicative
factor in the absence of noise. The 15-channel Savitzky–Golay filter fits
a quadratic and estimates its first derivative per channel. Divide by the
wavelength spacing in nanometres for a derivative per nanometre.

```python
from n4m.transform.scatter import SNV
from n4m.transform.smoothing import SavitzkyGolay

corrected = SNV().fit_transform(spectra)
derivative = SavitzkyGolay(window_length=15, polyorder=2, deriv=1).fit_transform(corrected)
```

**Split.** The Kennard–Stone algorithm chooses calibration samples that cover
the spectral space by successively adding distant spectra. The remaining
20 spectra form a validation set chosen using the predictors.

```python
from n4m.model_selection.splitters import KennardStone

train, test = KennardStone(test_size=0.25).split(derivative)
```

**Fit and predict.** A three-component PLS regression is calibrated on the
calibration samples and predicts the validation samples. The root mean square
error of prediction (RMSEP) summarises the accuracy.

```python
from n4m.estimators.regression.latent import PLS

model = PLS(n_components=3).fit(derivative[train], water[train])
predicted = model.predict(derivative[test]).ravel()
rmsep = np.sqrt(np.mean((predicted - water[test]) ** 2))
print(f"RMSEP = {rmsep:.2f} percentage points")  # RMSEP = 0.09 percentage points
```

**Compare with a package you know.** If scikit-learn is installed, its PLS
regression with three components gives a maximum absolute difference of
about `1.7e-13` percentage points on this example with scikit-learn 1.9.1. Rounding can vary.

```python
from sklearn.cross_decomposition import PLSRegression

reference = PLSRegression(n_components=3).fit(derivative[train], water[train])
print(np.max(np.abs(reference.predict(derivative[test]).ravel() - predicted)))
```

The [Python guide](../bindings/python.md) introduces the full package and the
separately packaged `pls4all` subset.

## The same methods in other languages

Use the installation instructions above.
The method names and parameters follow the conventions of each language; see the
[catalogue](../methods/index.md) for individual methods.

### R

The R package fits a two-component PLS regression with the usual formula
interface and predicts four new samples.

```r
install.packages("n4m", repos = c("https://gbeurier.r-universe.dev", getOption("repos")))
x1 <- seq_len(24)
x2 <- sin(x1)
df <- data.frame(x1, x2, y = 2 * x1 - x2)
fit <- n4m::pls(y ~ ., data = df[1:20, ], ncomp = 2)
predict(fit, newdata = df[21:24, ])
```

The [R guide](../bindings/r.md) also explains how to build the package from source.

### MATLAB and GNU Octave

After compiling the functions with the [MATLAB and Octave guide](../bindings/matlab.md)
and adding `bindings/matlab` to the path, this applies SNV to two small spectra.

```matlab
X = [1 2 3; 4 5 6];
Xt = n4m.snv_transform(X);
disp(Xt);
```

### JavaScript in the browser

The JavaScript package runs the same core inside a web page, through
WebAssembly, a format that lets compiled code run in any modern browser. The
[JavaScript guide](../bindings/js.md) shows how to load it, fit a model and
predict.

### Rust

The Rust crate calls the same core library. The
[Rust guide](https://github.com/GBeurier/nirs4all-methods/tree/main/bindings/rust/n4m)
covers installation, model fitting and saving a fitted model.

## Next steps

- [How we validate](concepts.md) explains what the statuses on the method pages
  mean.
- The [catalogue](../methods/index.md) helps you choose a method by analytical task.
- To save a fitted model and reload it later, see the
  [serialization guide](../architecture/serialization.md) in the developer section.
