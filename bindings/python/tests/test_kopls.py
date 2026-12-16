# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Compare kernel OPLS with explicit deflation in ml-pls 4.4.1."""

import json
import os
import subprocess

import numpy as np
import pytest
from n4m import roles


def centered_gram(x, z, kernel):
    def gram(a):
        if kernel == "linear":
            return a @ x.T
        return np.exp(-0.2 * ((a[:, None, :] - x) ** 2).sum(axis=2))

    train, query = gram(x), gram(z)
    offset = train.mean() - train.mean(axis=0)
    return [k - k.mean(axis=1, keepdims=True) + offset for k in (train, query)]


@pytest.mark.parametrize("kernel", ["linear", "rbf"])
@pytest.mark.parametrize("rank,orth", [(1, 0), (1, 1), (1, 2), (2, 2)])
def test_ml_pls(kernel, rank, orth):
    """Set N4M_ML_PLS_ROOT to a directory with npm install ml-pls@4.4.1."""
    root = os.getenv("N4M_ML_PLS_ROOT")
    if not root:
        pytest.skip("set N4M_ML_PLS_ROOT for live ml-pls comparisons")
    rng = np.random.default_rng(515)
    x, y, z = (rng.normal(size=s) for s in ((35, 7), (35, rank), (8, 7)))
    train, query = centered_gram(x, z, kernel)
    code = """
import {KOPLS} from "ml-pls";
import {Matrix} from "ml-matrix";
import {readFileSync} from "node:fs";
const args = JSON.parse(readFileSync(0,"utf8"));
const kernel = {compute: (x, y) => new Matrix(y ? args.query : args.train)};
const model = new KOPLS({kernel, predictiveComponents:args.rank, orthogonalComponents:args.orth});
model.train(args.x,args.y);
console.log(JSON.stringify(model.predict(args.z).prediction.to2DArray()));
"""
    data = {
        "train": train.tolist(),
        "query": query.tolist(),
        "x": x.tolist(),
        "z": z.tolist(),
        "y": (y - y.mean(0)).tolist(),
        "rank": rank,
        "orth": orth,
    }
    response = subprocess.run(
        ["node", "--input-type=module", "-e", code],
        cwd=root,
        input=json.dumps(data),
        capture_output=True,
        text=True,
        check=True,
    )
    expected = np.asarray(json.loads(response.stdout)) + y.mean(0)
    model = roles.KOPLS(
        n_components=rank, n_orthogonal=orth, kernel=kernel, gamma=0.2
    ).fit(x, y)
    np.testing.assert_allclose(
        model.predict(z).reshape(expected.shape), expected, atol=1e-12, rtol=1e-10
    )
    with pytest.raises(RuntimeError):
        model.to_n4me()
    if os.getenv("N4M_FAMILY_INPUTS") and (kernel, rank, orth) == ("rbf", 1, 1):
        from benchmarks.cross_binding.family_primaries import record

        record("models.pls.kopls", expected)
    restored = roles.KOPLS.from_n4me(model.to_n4me(allow_training_rows=True))
    np.testing.assert_array_equal(restored.predict(z).ravel(), model.predict(z).ravel())


def test_single_response_equation():
    rng = np.random.default_rng(221)
    x, y, z = (rng.normal(size=s) for s in ((35, 7), (35,), (8, 7)))
    k, kt = centered_gram(x, z, "rbf")
    yc = y - y.mean()
    c = yc / np.sqrt(yc @ k @ yc)
    t = k @ c
    o = (k - np.outer(t, t)) @ t
    oz = (kt - np.outer(kt @ c, t)) @ t
    tz = kt @ c - oz * (o @ t) / (o @ o)
    t -= o * (o @ t) / (o @ o)
    expected = y.mean() + tz * (t @ yc) / (t @ t)
    model = roles.KOPLS(gamma=0.2).fit(x, y)
    np.testing.assert_allclose(
        model.predict(z).ravel(), expected, atol=1e-12, rtol=1e-10
    )
    with pytest.raises(RuntimeError):
        roles.KOPLS(n_components=2).fit(x, y)
