"""Training-only FastAOM screens, score shrinkage and kernel selection."""

import numpy as np
import pytest
from n4m import roles
from n4m._errors import N4MError

CHAINS = {
    "chain_offsets": [0, 1, 2],
    "op_kinds": [0, 7],
    "param_offsets": [0, 0, 1],
    "chain_params": [1.0],
    "pls_components": [2],
    "ridge_lambdas": [0.3],
    "component_shrinkage_gamma": 0.5,
    "screen_rank": 3,
}


def data():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(42, 8))
    y = x[:, 2] + rng.normal(size=len(x))
    return x, y, rng.normal(size=(8, 8)), np.arange(len(y)) % 3


def transforms(p):
    z = np.stack([np.ones(p), np.arange(p)], axis=1)
    return np.eye(p), np.eye(p) - z @ np.linalg.pinv(z)


def screen(x, y):
    x = x - x.mean(0)
    y = y - y.mean()
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    energy = s[:3, None] * vt[:3]
    return np.array(
        [
            np.linalg.norm(y @ x @ a) ** 2
            / (np.linalg.norm(energy @ a) ** 2 * (y @ y) + 1e-12)
            for a in transforms(x.shape[1])
        ]
    )


def test_truncated_screen_by_fold():
    pls = pytest.importorskip("sklearn.cross_decomposition")
    x, y, _, ids = data()
    fit = roles.AOMChainRidgePLS(**CHAINS, policy="single").fit(x, y, fold_ids=ids)
    np.testing.assert_allclose(
        fit.fit_result_["screen_scores"].ravel(), screen(x, y), atol=1e-11, rtol=0
    )
    pred = np.zeros_like(y)
    for k in range(3):
        train = ids != k
        a = transforms(x.shape[1])[np.argmax(screen(x[train], y[train]))]
        model = pls.PLSRegression(2, scale=False).fit(x[train] @ a, y[train])
        t = model.x_scores_
        c = np.linalg.solve(
            t.T @ t + 0.3 * np.diag(np.sqrt([1, 2])), t.T @ (y[train] - y[train].mean())
        )
        pred[~train] = y[train].mean() + model.transform(x[~train] @ a) @ c
    np.testing.assert_allclose(
        fit.fit_result_["oof_predictions"].ravel(), pred, atol=1e-10, rtol=0
    )


@pytest.mark.parametrize("policy", ["hard", "soft"])
def test_adaptive_prediction(policy):
    x, y, z, ids = data()
    opts = (
        {"early_stop_patience": 2}
        if policy == "hard"
        else {"rho": 0.01, "cd_iters": 300, "max_mixture_size": 2}
    )
    fit = roles.AOMChainRidgePLS(**CHAINS, policy=policy, **opts).fit(
        x, y, fold_ids=ids
    )
    result = fit.fit_result_
    assert result["intercept"].shape == (1, 1)
    np.testing.assert_allclose(
        result["intercept"].ravel(), fit.predict(np.zeros((1, x.shape[1]))), atol=1e-12, rtol=0
    )
    # Reconstruct the prediction independently from successive cross-kernels.
    r = y - y.mean()
    matrices = transforms(x.shape[1])
    blocks = [
        (x - x.mean(0)) @ matrices[b] for b in result["screened_chain_ids"].ravel()
    ]
    queries = [
        (z - x.mean(0)) @ matrices[b] for b in result["screened_chain_ids"].ravel()
    ]
    train, query = [], []
    pred = np.full(len(z), y.mean())
    for i, a in enumerate(result["mixture_path"]):
        u = np.stack([b @ b.T @ r for b in blocks], axis=1)
        v = np.stack(
            [q @ b.T @ r for q, b in zip(queries, blocks, strict=True)], axis=1
        )
        for t, w in zip(train, query, strict=True):
            v -= np.outer(w, t @ u)
            u -= np.outer(t, t @ u)
        if policy == "hard":
            assert np.argmax(a) == np.argmax((r @ u) ** 2 / np.sum(u**2, axis=0))
        else:
            residual = r.copy()
            expected = np.zeros(u.shape[1])
            for _ in range(300):
                previous = expected.copy()
                for j, column in enumerate(u.T):
                    residual += expected[j] * column
                    expected[j] = max(0, (column @ residual - 0.01) / (column @ column))
                    residual -= expected[j] * column
                if max(abs(expected - previous)) < 1e-10:
                    break
            np.testing.assert_allclose(a, expected, atol=1e-11, rtol=0)
        norm = np.linalg.norm(u @ a)
        t, w = u @ a / norm, v @ a / norm
        train.append(t)
        query.append(w)
        pred += w * (t @ r) / (1 + 0.3 * np.sqrt(i + 1))
        r -= t * (t @ r)
    for model in [fit, fit.from_n4me(fit.to_n4me())]:
        np.testing.assert_allclose(model.predict(z).ravel(), pred, rtol=0, atol=1e-11)


@pytest.mark.parametrize("policy", ["hard", "soft"])
def test_published_chain(policy):
    bases = pytest.importorskip("aom_nirs.fast.bases")
    from aom_nirs.fast.lowrank import fit_lowrank_bases
    from aom_nirs.fast.models.hard_aom_chain_pls_ridge import HardAOMChainPLSRidge
    from aom_nirs.fast.models.soft_aom_chain_pls_ridge import SoftAOMChainPLSRidge
    from aom_nirs.fast.operator_chain import OperatorChain
    from aom_nirs.fast.screening import fast_covariance_screen
    from aom_nirs.pls.operators import DetrendProjectionOperator, IdentityOperator

    x, y, z, ids = data()
    raw = [bases.RawBase()]
    lr = fit_lowrank_bases(raw, x, y, rank=3)
    chains = [
        OperatorChain([op])
        for op in [IdentityOperator(8), DetrendProjectionOperator(1, 8)]
    ]
    scores = fast_covariance_screen(lr, chains)
    stock = HardAOMChainPLSRidge if policy == "hard" else SoftAOMChainPLSRidge
    opts = {} if policy == "hard" else {"rho": 0.01, "cd_iters": 300}
    model = stock(
        raw,
        lr,
        [(0, c.chain) for c in scores],
        n_components=2,
        lambdas=[0.3],
        component_shrinkage_gamma=0.5,
        **opts,
    ).fit(x, y)
    fit = roles.AOMChainRidgePLS(**CHAINS, policy=policy, **opts).fit(
        x, y, fold_ids=ids
    )
    np.testing.assert_allclose(
        np.sort(fit.fit_result_["screen_scores"].ravel())[::-1],
        [c.score for c in scores],
        atol=1e-11,
        rtol=0,
    )
    np.testing.assert_allclose(
        fit.predict(z).ravel(),
        model.predict(z).ravel(),
        atol=1e-11,
        rtol=0,
    )


def test_sparse_kernel():
    x, y, z, ids = data()
    params = {
        "op_kinds": [0, 7],
        "param_offsets": [0, 0, 1],
        "op_params": [1.0],
        "alphas": [0.3],
        "weight_strategy": "sparse_nnls",
        "nnls_iters": 300,
        "max_chains": 1,
        "block_scaling": "none",
    }
    fit = roles.AOMRidgeMKLSuperblock(**params).fit(x, y, fold_ids=ids)
    yc = y - y.mean()
    blocks = [(x - x.mean(0)) @ a for a in transforms(8)]
    u = np.stack([b @ b.T @ yc for b in blocks])
    j = np.argmax((u @ yc) / np.linalg.norm(u, axis=1))
    np.testing.assert_allclose(fit.fit_result_["mkl_weights"].ravel(), np.eye(2)[j])
    b = blocks[j]
    pred = (z - x.mean(0)) @ transforms(8)[j] @ np.linalg.solve(
        b.T @ b + 0.3 * np.eye(8), b.T @ yc
    ) + y.mean()
    np.testing.assert_allclose(fit.predict(z).ravel(), pred, atol=1e-10, rtol=0)
    with pytest.raises(N4MError, match="one response"):
        roles.AOMRidgeMKLSuperblock(**params).fit(
            x, np.stack([y, y], axis=1), fold_ids=ids
        )
