"""Coordinate distances in a shared source and target frame."""

import numpy as np
import pytest
from n4m import roles
from n4m.domain_adaptation.metrics import transfer_metrics
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("components", [2, 4])
def test_pooled_transfer_distances(paired, components):
    rng = np.random.default_rng(12)
    source = rng.normal(size=(60, 4))
    for target in (source + 5, source + rng.normal(size=source.shape)):
        frame = PCA(n_components=components, svd_solver="full").fit(
            np.vstack((source, target))
        )
        x, y = frame.transform(source), frame.transform(target)
        distances = cdist(x, y)
        centroid = np.linalg.norm(x.mean(axis=0) - y.mean(axis=0))
        spread = np.linalg.norm(np.cov(x.T) - np.cov(y.T)) + 0.5 * (
            distances.min(axis=0).mean() + distances.min(axis=1).mean()
        )
        for trust in (False, True):
            result = roles.TransferMetrics(
                n_components=components, paired=paired, compute_trust=trust
            ).run(source, X_target=target)
            assert result["centroid_distance"] == pytest.approx(centroid, abs=1e-12)
            assert result["spread_distance"] == pytest.approx(spread, abs=1e-12)
            assert ("trustworthiness" in result) == trust
            assert np.isfinite(result["cka_similarity"]) == paired


def test_transfer_constant_shift_and_incompatible_axes():
    source = np.ones((7, 4))
    metric = roles.TransferMetrics(compute_trust=False)
    shifted = metric.run(source, X_target=np.full((12, 4), 6.0))
    for key in ("centroid_distance", "spread_distance"):
        assert shifted[key] == pytest.approx(10.0, abs=1e-12)
    rng = np.random.default_rng(23)
    unequal = transfer_metrics(
        rng.normal(size=source.shape), rng.normal(size=(12, 5)), k_neighbors=2
    )
    assert np.isnan(unequal["centroid_distance"])
    assert np.isnan(unequal["spread_distance"])
    assert np.isfinite(unequal["evr_target"])
