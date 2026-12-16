"""Shared filter scenarios for the native and SDK qualification runs."""

from collections.abc import Iterator

import numpy as np


def filter_cases(method: str) -> Iterator[tuple[str, np.ndarray, np.ndarray, dict]]:
    quality = {
        "max_nan_ratio": 0.25,
        "max_zero_ratio": 0.5,
        "min_variance": 0.02,
        "min_value": -1,
        "max_value": 3,
    }
    for seed, n, p in ((112, 47, 5), (218, 29, 8)):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(n, p)) * np.linspace(0.5, 2.0, p)
        x[-2:] *= 6
        y = np.r_[rng.lognormal(mean=1.2, sigma=0.6, size=n - 2), 0.08, 60]
        if method == "filters.y_outlier":
            for strategy in ("iqr", "zscore", "percentile", "mad"):
                yield (
                    f"{strategy}-{seed}",
                    x,
                    y,
                    {
                        "method": strategy,
                        "threshold": 1.5,
                        "lower_percentile": 10,
                        "upper_percentile": 85,
                    },
                )
        elif method == "filters.x_outlier":
            for strategy in ("mahalanobis", "pca_residual", "pca_leverage"):
                params = {"method": strategy, "n_components": 2}
                if strategy == "mahalanobis":
                    params = {"method": strategy}
                yield f"{strategy}-{seed}", x, y, params
            # Three components of five or eight columns: the PCA-score path.
            yield f"mahalanobis-pca3-{seed}", x, y, {"method": "mahalanobis", "n_components": 3}
        elif method == "filters.high_leverage":
            for strategy, components, center, cutoff in (
                ("hat", 0, True, None),
                ("hat", 0, False, 0.3),
                ("pca", 2, True, 0.2),
            ):
                yield (
                    f"{strategy}-center{int(center)}-{seed}",
                    x,
                    y,
                    {
                        "method": strategy,
                        "n_components": components,
                        "center": center,
                        "absolute_threshold": cutoff,
                    },
                )
        elif method == "filters.spectral_quality":
            spectra = np.tile(np.linspace(0.5, 1.5, p), (9, 1))
            spectra[1, 0] = np.nan
            spectra[2, : p // 2] = np.nan
            spectra[3, : p // 2] = 0
            spectra[4, : p // 2 + 1] = 0
            spectra[5] = 1
            spectra[6, 0] = -2
            spectra[7, -1] = 4
            yield f"quality-checks-{p}", spectra, y[: len(spectra)], quality
        elif method == "filters.composite":
            spectra = rng.normal(loc=1, scale=0.3, size=(n, p))
            spectra[-4] = 0
            spectra[-3] = 1
            spectra[-2] = 2.9
            spectra[-1] = 6.0
            cfg = {
                "method": "hat",
                "n_components": 0,
                "center": True,
                "absolute_threshold": 0.3,
            }
            for mode in ("any", "all"):
                yield (
                    f"exclude-{mode}-{seed}",
                    spectra,
                    y,
                    {"mode": mode, "leverage": cfg, "quality": quality},
                )
