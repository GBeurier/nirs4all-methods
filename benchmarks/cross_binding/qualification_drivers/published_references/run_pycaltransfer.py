"""Published pycaltransfer calibration-transfer functions (Python package, GitLab chemsoftware/python/pycaltransfer).

    python -I run_pycaltransfer.py OPERATION WORKDIR

Same request.json / binary64 exchange as the R drivers. The package is fitted with ``X_primary`` the target domain and
``X_secondary`` the source domain, and applies ``X_secondary @ F + a``.

  ds_pc   ds_pc_transfer_fit(target, source, max_ncp)               Wang, Veltkamp & Kowalski 1991 (PCR form)
  pds_pls pds_pls_transfer_fit(target, source, max_ncp, ww)         Wang & Kowalski 1991 / Bouveresse & Massart 1996
"""

import json
import sys
from importlib import metadata
from pathlib import Path

import numpy as np

operation, workdir = sys.argv[1], Path(sys.argv[2])
request = json.loads((workdir / "request.json").read_text())
params = request["params"]


def read_input(name):
    rows, cols = request["inputs"][name]
    return np.fromfile(workdir / f"{name}.f64", dtype="<f8").reshape(rows, cols)


import sklearn
from pycaltransfer import caltransfer

source, target, evaluate = (
    read_input("source"),
    read_input("target"),
    read_input("evaluate"),
)
if operation == "ds_pc":
    matrix, offset = caltransfer.ds_pc_transfer_fit(target, source, params["max_ncp"])
elif operation == "pds_pls":
    matrix, offset = caltransfer.pds_pls_transfer_fit(
        target, source, params["max_ncp"], params["ww"]
    )
else:
    raise SystemExit(f"unknown operation {operation}")
corrected = np.ascontiguousarray(evaluate @ matrix + offset, dtype="<f8")
corrected.tofile(workdir / "corrected.f64")
(workdir / "response.json").write_text(
    json.dumps(
        {
            "outputs": {"corrected": list(corrected.shape)},
            "versions": {
                "Python": ".".join(map(str, sys.version_info[:3])),
                "pycaltransfer": metadata.version("pycaltransfer"),
                "scikit-learn": sklearn.__version__,
                "numpy": np.__version__,
            },
            "notes": {},
        }
    )
)
