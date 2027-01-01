# Python binding

`n4m` is the full current ctypes binding over **libn4m (ABI {{ n4m_abi_version }})**. It exposes
ABI introspection, context/config lifecycles, and the method surface through
role subpackages that mirror the `n4m.<role>` namespace. See
the [Python package README](https://github.com/GBeurier/nirs4all-methods/blob/main/bindings/python/README.md) for installation and loader rules, and the
[ABI 2.0 migration guide](../MIGRATION_ABI2.md) for the old→new mapping.

## Install

```bash
python -m pip install nirs4all-methods
```

The wheel contains the compiled library. Add `pls4all` for the smaller
package, and `scikit-learn` to use the methods in scikit-learn pipelines.

## Hello-version

```python
import n4m

print(n4m.abi_version())

with n4m.Context() as ctx:
    ctx.seed = 42
    assert ctx.seed == 42
```

## Role packages (ABI 2.x)

Import estimators and transformations from the corresponding role packages.

```python
from n4m.estimators.regression.regularized import Ridge, RidgePLS
from n4m.estimators.regression.latent import PLS, PCR
from n4m.transform.scatter import SNV, MSC
from n4m.transform.smoothing import SavitzkyGolay
from n4m.feature_selection.wrapper import CARS
from n4m.model_selection.splitters import KennardStone
from n4m.domain_adaptation.orthogonalization import EPO
from n4m.augmentation.noise import GaussianAdditiveNoise
from n4m.ensemble import AOMRidgeBlender
from n4m.compose.aom_superblock import AOMRidgePLSSuperblock
from n4m.decomposition import FlexiblePCA
```

The binding can pass compatible NumPy arrays as strided matrix views.
Dtype conversions and input validation can involve copies. Check the
estimator's interface before using it in a scikit-learn pipeline.

For verified migration tooling, `pls4all.export_linear_predictor_n4mm(...)`
constructs an N4MM predictor with the PREDICT and AFFINE capabilities from finite affine coefficients and intercepts.
It does not deserialize a foreign pickle/joblib model or retrain; the caller
must first attest that the source predictor is exactly affine.  The imported
model intentionally does not expose a latent PLS transform.
