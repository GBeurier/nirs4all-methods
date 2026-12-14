"""Check GLOSH against high-precision Euclidean distances on the two-band profile."""

import os

import numpy as np
from hdbscan import HDBSCAN
from mpmath import mp

from benchmarks.cross_binding import qualify_published_diagnostics as q
from benchmarks.cross_binding.model_references.partial_outputs import reflectance

m, l, i, p, pr = next(row for row in q.cases() if row[0] == q.HDBSCAN)
n, width = i["X"].shape
x = reflectance(max(40, n), 120, 21)[0][:n, np.linspace(0, 119, width, dtype=int)]
a = q.native(m, dict(X=x), p, pr, None)
b = q.evaluate(m, dict(X=x), p, rscript=os.environ["N4M_RSCRIPT"])
q.align_clusters(a, b)
for d in (50, 80):
    with mp.workdps(d):
        xx = [mp.matrix(t.tolist()) for t in x]
        z = np.array([[float(mp.norm(row - other)) for row in xx] for other in xx])
        ref = HDBSCAN(
            algorithm="generic",
            metric="precomputed",
            min_cluster_size=p["min_cluster_size"],
            min_samples=p["min_samples"] - 1,
        ).fit(z)
        for t in (a, b):
            err = abs(t["outlier_scores"] - ref.outlier_scores_)
            print(
                d, err.max(), (err / (1e-12 + abs(ref.outlier_scores_) * 1e-10)).max()
            )
            ratio = (err / (1e-12 + abs(ref.outlier_scores_) * 1e-10)).max()
            if t is a:
                assert ratio <= 1 and err.max() <= 2.36e-16
            else:
                assert ratio > 1
