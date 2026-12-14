"""Binding contracts for transfer metrics, randomization and outlier masks."""

import numpy as np
import pytest
from n4m._errors import N4MError
from n4m.domain_adaptation.metrics import transfer_metrics
from n4m.roles import LocalDensity, Randomization, TransferMetrics, XOutlierFilter


def test_transfer_metrics_pairing_and_domain():
    source = np.array([[0.0], [1.0], [3.0], [10.0], [15.0]])
    target = source[[2, 3, 0, 4, 1]]
    direct = transfer_metrics(source, target, 1, 1, paired=True)
    role = TransferMetrics(n_components=1, k_neighbors=1, paired=True)
    result = role.run(source, X_target=target)
    assert result.keys() == direct.keys()
    for name in result:
        assert result[name] == pytest.approx(direct[name], abs=1e-12, nan_ok=True)
    assert direct["trustworthiness"] == pytest.approx(4 / 15, abs=1e-12)
    assert direct["cka_similarity"] == pytest.approx(0.001661979768703023, abs=1e-12)
    unpaired = transfer_metrics(source, target[:-1], 1, 1)
    assert np.isnan(unpaired["cka_similarity"])
    assert unpaired["covariance_similarity"] == pytest.approx(1.0)
    with pytest.raises(N4MError):
        role.run(source, X_target=target[:-1])
    with pytest.raises(N4MError):
        transfer_metrics(source[:-1], target[:-1], 1, 2)


def test_randomization_null_calibration():
    rng = np.random.default_rng(20261212)
    p_values = []
    for seed in range(400):
        x, y = rng.normal(size=(2, 20))
        method = Randomization(
            n_components=1, n_permutations=99, randomization_seed=seed, alpha=1
        )
        result = method.fit(x[:, None], y).fit_result_
        p_values.append(np.asarray(result["p_values"]).item())
    p_values = np.sort(p_values)
    ranks = np.arange(len(p_values)) / len(p_values)
    assert (
        max(np.max(p_values - ranks), np.max(ranks + 1 / len(p_values) - p_values))
        < 0.1
    )


def test_outlier_masks_and_record_validation():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(50, 2))
    x[-1] = [12, -12]
    draws = [rng.permutation(len(x)) for _ in range(500)]
    robust = XOutlierFilter(method="robust_mahalanobis")
    assert not robust.fit(x, draws=draws).get_mask(x)[-1]
    with pytest.raises(N4MError, match="mcd.start"):
        robust.fit(x, draws=draws[:-1])

    forest = XOutlierFilter(method="isolation_forest", threshold=0.55, n_estimators=16)
    x = np.array([[0.0], [0.0], [0.0], [10.0]])
    np.testing.assert_array_equal(forest.fit(x).get_mask(x), [True, True, True, False])

    x = np.r_[np.zeros(23), 10.0][:, None]
    paper = LocalDensity(neighbourhood="k_distance", n_neighbors=20).run(x)
    np.testing.assert_array_equal(paper["lof_values"].ravel(), np.ones(23))
    assert paper["lof_status"][-1] == 4  # Infinite LOF is omitted from the finite values.
    lof = XOutlierFilter(method="lof", threshold=2e11)
    np.testing.assert_array_equal(lof.fit(x).get_mask(x.copy()), x.ravel() == 0)
    stock = XOutlierFilter(method="lof", threshold=2e11, preset="sklearn_1_9")
    assert stock.fit(x).get_mask(x).all()
