# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Independent multiple precision controls on the operands of the reference campaign."""

import numpy as np
from mpmath import mp


def matrix(field):
    return np.array(field["data"]).reshape(field["rows"], field["cols"])


def center(x):
    means = mp.ones(1, x.rows) * x / x.rows
    return x - mp.ones(x.rows, 1) * means, means


def rosa(x, y, z, k):
    """Canonical ROSA via a generalized Rayleigh quotient on each centred block."""
    x, m = center(mp.matrix(x))
    y, b = center(mp.matrix(y))
    z = mp.matrix(z) - mp.ones(len(z), 1) * m
    fitted = mp.ones(z.rows, 1) * b
    scores = []
    choices = []
    for _ in range(k):
        best = -1
        for start in range(0, x.cols, 8):
            block = x[:, start : start + 8]
            cross = block.T * y
            a = block * cross
            # Whiten the predictor scores by Cholesky. Never use native SVDs.
            lower = mp.cholesky(a.T * a)
            whiten = a * lower.T**-1
            g = whiten.T * y
            _, directions = mp.eigsy(g * (y.T * y) ** -1 * g.T)
            w = cross * mp.lu_solve(lower.T, directions[:, y.cols - 1])
            t = block * w
            u = z[:, start : start + 8] * w
            for prev, query in scores:
                h = mp.fdot(t, prev)
                t -= h * prev
                u -= h * query
            u /= mp.norm(t)
            t /= mp.norm(t)
            strength = mp.norm(t.T * y)
            if strength > best:
                winner = (t, u, start)
                best = strength
        t, u, start = winner
        choices.append(start)
        scores.append((t, u))
        load = t.T * y
        fitted += u * load
        y -= t * load
    return fitted, choices


def cox(x, y, z, k):
    """Null deviance, PLS deflation and grouped Breslow likelihood."""
    x, m = center(mp.matrix(x))
    z = mp.matrix(z) - mp.ones(len(z), 1) * m
    for j in range(x.cols):
        sd = mp.norm(x[:, j]) / mp.sqrt(x.rows)
        x[:, j] /= sd
        z[:, j] /= sd
    time, event = y.T
    hazard = mp.zero
    d = mp.zeros(x.rows, 1)
    groups = []
    for v in np.unique(time):
        ids = np.flatnonzero(time == v).tolist()
        deaths = [i for i in ids if event[i]]
        hazard += mp.mpf(len(deaths)) / int(sum(time >= v))
        for i in ids:
            r = event[i] - hazard
            d[i] = mp.sign(r) * mp.sqrt(-2 * (r + (mp.log(hazard) if event[i] else 0)))
        groups.append((ids, deaths))
    d, _ = center(d)
    t, u = mp.zeros(x.rows, k), mp.zeros(z.rows, k)
    for j in range(k):
        w = x.T * d
        w /= mp.norm(w)
        a = x * w
        t[:, j] = a
        u[:, j] = z * w
        h = a.T / mp.fdot(a, a)
        z -= u[:, j] * (h * x)
        x -= a * (h * x)
        d -= a * (h * d)
    beta = mp.zeros(k, 1)
    last = None
    stock = None
    for iteration in range(1, 201):
        eta = t * beta
        score, info = mp.zeros(k, 1), mp.zeros(k)
        risk, s, cov = mp.zero, mp.zeros(k, 1), mp.zeros(k)
        ll = mp.zero
        for ids, deaths in reversed(groups):
            for i in ids:
                a = t[i, :].T
                weight = mp.exp(eta[i])
                risk += weight
                s += weight * a
                cov += weight * (a * a.T)
            for i in deaths:
                ll += eta[i] - mp.log(risk)
                score += t[i, :].T - s / risk
                info += cov / risk - (s * s.T) / risk**2
        if last is not None and stock is None and abs(1 - last / ll) <= mp.mpf(1e-12):
            stock = (iteration - 1, t * beta, u * beta)
        last = ll
        delta = mp.lu_solve(info, score)
        beta += delta
        if mp.norm(delta, mp.inf) < mp.mpf(1e-14):
            return t * beta, u * beta, iteration, stock
    raise ArithmeticError("Cox step tolerance not attained")


def localized(x, reference):
    """Five-channel truncated windows with explicit fitted reference."""
    out = mp.matrix(x)
    for j in range(out.cols):
        sl = slice(max(0, j - 2), min(j + 3, out.cols))
        r = mp.matrix(reference[sl])
        a, m = center(r)
        for i, row in enumerate(x):
            b, v = center(mp.matrix(row[sl].tolist()))
            out[i, j] = m[0] + (row[j] - v[0]) * mp.fdot(a, a) / mp.fdot(a, b)
    return out


def vsn(x, weights, q):
    """Conditional on the recorded consensus, project with weighted QR."""
    w = mp.matrix(weights)
    out = mp.matrix(x)
    if q > 1:
        a = mp.matrix(
            [[mp.mpf(j + 1) ** i for i in range(q - 1)] for j in range(len(w))]
        )
        root = mp.diag([mp.sqrt(v) for v in w])
        design = root * a
    for i in range(out.rows):
        y = out[i, :].T
        if q > 1:
            y -= a * mp.qr_solve(design, root * y)[0]
        weighted = mp.matrix([u * v for u, v in zip(y, w, strict=True)])
        scale = mp.norm(center(weighted)[0]) / mp.sqrt(len(w) - 1)
        out[i, :] = y.T / scale
    return out


def wavelet(x, z, family):
    """Two analysis levels, then eigensolve on the smaller side of the centred data."""
    import pywt

    low, high = pywt.Wavelet(family).filter_bank[:2]
    if family == "haar":
        a = 1 / mp.sqrt(2)
        low, high = [a, a], [-a, a]

    def transform(row):
        data = list(map(mp.mpf, row))
        detail = []
        for _ in range(min(2, pywt.dwt_max_level(len(row), len(low)))):
            n = len(data)
            bands = [[], []]
            for i in range((n + len(low) - 1) // 2):
                segment = []
                for j in range(len(low)):
                    pos = 2 * i + 1 - j
                    if pos < 0:
                        pos = -1 - pos
                    if pos >= n:
                        pos = 2 * n - 1 - pos
                    segment.append(data[pos])
                for band, taps in zip(bands, (low, high), strict=True):
                    band.append(mp.fdot(segment, taps))
            data = bands[0]
            detail = bands[1] + detail
        return data + detail

    fit, m = center(mp.matrix([transform(row) for row in x]))
    query = mp.matrix([transform(row) for row in z]) - mp.ones(len(z), 1) * m
    wide = fit.rows < fit.cols
    vals, vectors = mp.eigsy(fit * fit.T if wide else fit.T * fit)
    projection = mp.zeros(fit.cols, 3)
    for i in range(3):
        j = len(vals) - 1 - i
        v = vectors[:, j]
        if wide:
            v = fit.T * v / mp.sqrt(vals[j])
        scores = query * v
        projection[:, i] = mp.sign(max(scores, key=abs)) * v
    return query * projection, fit, query, projection, vals


def sensitivity(jacobian, inputs, expected, error):
    """Normwise backward error of F(data) = reported output.

    Linearize at the exact solution and minimize the joint relative 2-norm
    of data and right-hand-side perturbations. The augmented Jacobian is
    [J ||data||, -I ||output||]. The identity block includes final rounding
    even for a constrained output (e.g. low rank predictions).
    """
    u, s, _ = np.linalg.svd(jacobian, full_matrices=False)
    scale = np.linalg.norm(inputs) / np.linalg.norm(expected)
    backward = np.linalg.norm((u.T @ error) / np.hypot(1, s * scale)) / np.linalg.norm(
        expected
    )
    return float(s[0] * scale), float(backward)


def paired_control(data, target, jacobian, native, stock):
    """Report MF6 errors separately for a native result and its stock reference."""
    from benchmarks.cross_binding.method_verdict import conditioning_state

    for arm in (native, stock):
        if arm.shape != target.shape or not np.isfinite(arm).all():
            raise ValueError("Invalid output for the paired precision control")
    error = native - target
    ref_error = stock - target
    kappa, backward = sensitivity(jacobian, data, target, error.ravel())
    scale = np.linalg.norm(target)
    forward = float(np.linalg.norm(error) / scale)
    reference = float(np.linalg.norm(ref_error) / scale)
    if not np.isfinite([kappa, backward, forward, reference]).all():
        raise ValueError("Nonfinite precision control")
    return {
        "digits": [50, 80],
        "kappa": kappa,
        "backward": backward,
        "native_error": forward,
        "reference_error": reference,
        "native_max_abs_error": float(abs(error).max()),
        "reference_max_abs_error": float(abs(ref_error).max()),
        "state": conditioning_state(kappa, backward, forward, reference),
        "reference_less_accurate": reference > forward,
    }


def model_jacobian(x, y, z, *, choices=None, steps=None, k=None):
    """Differentiate the selected smooth branch, holding events and block choices fixed."""
    import torch as t

    def prediction(x, y, z):
        z = z - x.mean(0)
        x = x - x.mean(0)
        if choices is not None:
            b = y.mean(0)
            y = y - b
            scores = []
            for j in choices:
                block = x[:, j : j + 8]
                w = block.T @ y
                q, r = t.linalg.qr(block @ w)
                v = t.linalg.qr(y)[0]
                g = t.linalg.svd(q.T @ v, full_matrices=False)[0][:, 0]
                w = w @ t.linalg.solve(r, g)
                a, u = block @ w, z[:, j : j + 8] @ w
                for prev, query in scores:
                    h = a @ prev
                    a = a - h * prev
                    u = u - h * query
                u = u / a.norm()
                a = a / a.norm()
                scores.append((a, u))
                b = b + t.outer(u, a @ y)
                y = y - t.outer(a, a @ y)
            return b.flatten()
        sd = x.square().mean(0).sqrt()
        x, z = x / sd, z / sd
        time, event = y.T
        risk = (time[:, None] <= time).double()
        h = risk.T @ (event / risk.sum(1))
        d = (event - h).sign() * (
            -2 * (event - h + event * h.clamp(min=1e-100).log())
        ).sqrt()
        d = d - d.mean()
        ts, us = [], []
        for _ in range(k):
            w = x.T @ d
            w = w / w.norm()
            a, u = x @ w, z @ w
            ts.append(a)
            us.append(u)
            v = a / (a @ a)
            z = z - t.outer(u, v @ x)
            x = x - t.outer(a, v @ x)
            d = d - a * (v @ d)
        a = t.stack(ts, 1)
        beta = t.zeros(k, dtype=x.dtype)
        for _ in range(steps):
            p = risk * (a @ beta).exp()
            p = p / p.sum(1, keepdim=True)
            mu = p @ a
            info = a.T @ ((event @ p)[:, None] * a) - mu.T @ (event[:, None] * mu)
            beta = beta + t.linalg.solve(info, (a - mu).T @ event)
        return t.cat((a @ beta, t.stack(us, 1) @ beta))

    args = tuple(t.as_tensor(a, dtype=t.float64) for a in (x, y, z))
    events = args[1]

    def continuous(*values):
        return (
            prediction(*values)
            if choices is not None
            else prediction(values[0], events, values[1])
        )

    if choices is None:
        args = args[::2]
    derivatives = t.autograd.functional.jacobian(continuous, args, vectorize=True)
    return np.hstack([d.flatten(1).numpy() for d in derivatives]), np.concatenate(
        [a.flatten().numpy() for a in args]
    )


def wavelet_jacobian(fit, query, projection):
    """Derivative of held-out scores with respect to centred wavelet matrices."""
    x, z, v = [np.asarray(a.tolist(), float) for a in (fit, query, projection)]
    lam, basis = np.linalg.eigh(x.T @ x)
    rows = []
    for row in range(len(z)):
        for j, axis in enumerate(v.T):
            idx = len(lam) - 1 - j
            keep = np.arange(len(lam)) != idx
            a = basis[:, keep]
            h = a @ ((a.T @ z[row]) / (lam[idx] - lam[keep]))
            test = np.zeros_like(z)
            test[row] = axis
            train = np.outer(x @ axis, h) + np.outer(x @ h, axis)
            rows.append(np.r_[train.ravel(), test.ravel()])
    return np.stack(rows), np.r_[x.ravel(), z.ravel()]


def scatter_jacobian(x, *, weights=None, q=None, reference=None):
    """Derivative with respect to the spectra and, for MSC, the common reference."""
    from scipy.linalg import block_diag

    p = x.shape[1]
    eye = np.eye(p)
    if reference is not None:
        data, ref = [], []
        for row in x:
            a, b = np.zeros_like(eye), np.zeros_like(eye)
            for j in range(p):
                sl = slice(max(0, j - 2), min(j + 3, p))
                r = reference[sl] - np.mean(reference[sl])
                y = row[sl] - np.mean(row[sl])
                h = (r @ r) / (y @ r)
                c = row[j] - np.mean(row[sl])
                a[j, sl] = h * (eye[j, sl] - 1 / len(r) - c * r / (y @ r))
                b[j, sl] = 1 / len(r) + c * (2 * r - h * y) / (y @ r)
            data.append(a)
            ref.append(b)
        return np.c_[block_diag(*data), np.vstack(ref)], np.r_[x.ravel(), reference]
    projection = eye
    if q > 1:
        basis = np.vander(np.linspace(-1, 1, p), q - 1)
        root = np.diag(np.sqrt(weights))
        projection = eye - basis @ np.linalg.pinv(root @ basis) @ root
    weighted = np.diag(weights) @ projection
    weighted -= weighted.mean(axis=0)
    blocks = []
    for row in x:
        a = weighted @ row
        blocks.append(
            (projection - np.outer(projection @ row, a @ weighted) / (a @ a))
            * np.sqrt(p - 1)
            / np.linalg.norm(a)
        )
    return block_diag(*blocks), x.ravel()


def whittaker(row, method):
    """Check all stopping decisions and residuals on the archived binary32 inputs."""
    from whittaker_precision import (
        CASES,
        backward_error,
        control,
        native_baseline,
        pybaselines,
    )

    fit, x = archived(row["scenario"])
    role, opts = CASES[method]
    exact = []
    back = []
    kappa = []
    scales = []
    solves = 0
    native = native_baseline(role, fit, x, **opts)
    for i, y in enumerate(x):
        hist = control(y, 80, **opts)
        np.testing.assert_array_equal(hist, control(y, 50, **opts))
        _, info = getattr(pybaselines.Baseline(), method)(y, **opts)
        assert len(info["tol_history"]) == len(hist)
        solves += len(hist)
        exact.append(hist[-1])
        d = np.diff(np.eye(len(y)), axis=0)
        d2 = np.diff(d, axis=0)
        penalty = opts["lam"] * (d2.T @ d2)
        first = opts.get("lam_1", 0)
        previous = None
        for j, target in enumerate(hist):
            limit = {"max_iter": j} if j else {"max_iter": 1, "tol": 1e6}
            current = native_baseline(role, fit, y[None, :], **opts, **limit)[0]
            np.testing.assert_allclose(current, target, atol=1e-8, rtol=0)
            # Repeated values need not imply stopping. One arPLS row cycles
            # with period five up to the configured iteration limit.
            stock = (
                y - getattr(pybaselines.Baseline(), method)(y, max_iter=j, **opts)[0]
            )
            np.testing.assert_allclose(stock, target, atol=1e-8, rtol=0)
            if previous is not None:
                back.append(backward_error(y, current, previous, **opts))
            else:
                w = np.ones_like(y)
                if first:
                    v = np.vander(np.linspace(-1, 1, len(y)), 3)
                    w = (
                        np.where(
                            y > v @ np.linalg.lstsq(v, y, rcond=None)[0],
                            opts["p"],
                            1 - opts["p"],
                        )
                        ** 2
                    )
                a = penalty + first * (d.T @ d) + np.diag(w)
                z = y - current
                back.append(
                    np.linalg.norm(
                        opts["lam"] * d2.T @ (d2 @ z)
                        - w * current
                        - first * d.T @ (d @ current),
                        np.inf,
                    )
                    / (
                        np.linalg.norm(a, np.inf) * np.linalg.norm(z, np.inf)
                        + np.linalg.norm(w * y + first * d.T @ (d @ y), np.inf)
                    )
                )
            previous = current
        np.testing.assert_array_equal(current, native[i])
        final = np.asarray(
            next(r for r in row["runs"]["cli"] if r["role"] == "reference")["output"][
                "final_weights"
            ][i]
        )
        np.testing.assert_array_equal(
            stock,
            next(r for r in row["runs"]["cli"] if r["role"] == "reference")["output"][
                "values"
            ][i],
        )
        system = penalty + first * (d.T @ d) + np.diag(final)
        kappa.append(np.linalg.cond(system, 2))
        scales.append(np.linalg.norm(y - hist[-1]))
    np.testing.assert_array_equal(native, row["runs"]["cli"][0]["output"]["values"])
    # Translating the solved baseline into a corrected spectrum can amplify
    # relative error. Include that scale in the residual-output bound.
    amplification = max(1.0, np.linalg.norm(scales) / np.linalg.norm(exact))
    return (
        np.array(exact).ravel(),
        max(kappa) * amplification,
        max(back),
        solves,
        max(kappa),
    )


def archived(scenario):
    from benchmarks.cross_binding.published_references.scenarios import scenario_data

    # The archived spectral input files store binary32, subsequently widened.
    return tuple(
        a.astype(np.float32).astype(np.float64) for a in scenario_data(scenario)
    )


def evaluate(row):
    from benchmarks.cross_binding.model_references.partial_outputs import reflectance
    from benchmarks.cross_binding.vsn_reference import CASES

    m = row["method"].split(".")[-1]
    scenario = row["scenario"]
    native, stock = [
        next(r for r in row["runs"]["cli"] if r["role"] == role)
        for role in ("native", "reference")
    ]

    def values(run):
        out = run["output"]
        if isinstance(out, list):
            return np.concatenate(
                [
                    np.asarray(a["values"]).ravel()
                    for a in sorted(out, key=lambda a: a["name"])
                ]
            )
        return np.asarray(out["values"]).ravel()

    a, b = values(native), values(stock)
    details = {}
    if m in ("asls", "arpls", "iasls"):
        target, kappa, back, details["solves"], details["system_kappa"] = whittaker(
            row, m
        )
        errors = [v - target for v in (a, b)]
    else:

        def compute():
            if m == "vsn":
                name = scenario.split("-", 2)[2].rsplit("-", 1)[0]
                if name == "reflectance":
                    x, _, z = reflectance(24, 120, 21)
                    z = z[:3]
                else:
                    x, z = next(c.matrices() for c in CASES if c.name == name)
                block = x if scenario.endswith("calibration") else z
                from measure import fixture

                assert fixture(x, block) == row["fixture_sha256"]
                w = native["output"]["effective_weights"][0]
                q = native["conditioning_inputs"]["n_parameters"]
                return vsn(block, w, q), (
                    scatter_jacobian,
                    (block,),
                    {"weights": np.array(w), "q": q},
                )
            if m == "localized_msc":
                req = row["native_request"]
                x = matrix(req["eval"]["X"])
                r = req["params"]["reference"]
                return localized(x, r), (
                    scatter_jacobian,
                    (x,),
                    {"reference": np.array(r)},
                )
            if m == "wavelet_pca":
                name, family, _ = scenario.rsplit("-", 2)
                v, fit, z, proj, e = wavelet(*archived(name), family)
                details["gap"] = float(
                    min(e[len(e) - j] - e[len(e) - j - 1] for j in (1, 2, 3))
                    / e[len(e) - 1]
                )
                for j in range(3):
                    if mp.fdot(v[:, j], a[j::3]) < 0:
                        v[:, j] = -v[:, j]
                        proj[:, j] = -proj[:, j]
                    assert mp.fdot(v[:, j], b[j::3]) > 0
                return v, (wavelet_jacobian, (fit, z, proj), {})
            req = row["host_replay"][0]["request"]
            x, y, z = (
                matrix(req["inputs"]["X"]),
                matrix(req["inputs"]["Y"]),
                matrix(req["eval"]["X"]),
            )
            k = row["parameters"]["n_components"]
            if m == "rosa":
                value, chosen = rosa(x, y, z, k)
                details["blocks"] = chosen
                return value, (model_jacobian, (x, y, z), {"choices": chosen})
            assert m == "pls_cox"
            t, u, it, early = cox(x, y, z, k)
            details["steps"] = [it, early[0]]
            details["stock_stop_error"] = float(
                mp.norm(
                    mp.matrix(b) - mp.matrix(list(early[1]) + list(early[2])), mp.inf
                )
            )
            return mp.matrix(list(t) + list(u)), (
                model_jacobian,
                (x, y, z),
                {"steps": it, "k": k},
            )

        with mp.workdps(50):
            low, _ = compute()
            path = details.copy()
        with mp.workdps(80):
            exact, (jac, args, kwargs) = compute()
            for key in ("steps", "blocks"):
                assert path.get(key) == details.get(key)
            assert mp.norm(low - exact) < mp.mpf("1e-35") * mp.norm(exact)
            target = np.array(list(exact), float)
            errors = [
                np.array(list(mp.matrix(v) - mp.matrix(list(exact))), float)
                for v in (a, b)
            ]
        kappa, back = sensitivity(*jac(*args, **kwargs), target, errors[0])
    fn, fr = [float(np.linalg.norm(e) / np.linalg.norm(target)) for e in errors]
    return dict(
        max_abs=float(np.max(abs(errors[0]))),
        kappa=float(kappa),
        backward=float(back),
        native_error=fn,
        reference_error=fr,
        **details,
    )
