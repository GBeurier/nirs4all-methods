"""Replay a labelled Methods state in a native Core .n4a container."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from n4m.roles import MixedModel
from nirs4all_core._n4a import open_n4a_file, write_n4a_file

MEMBER = "methods/mixed.n4me"


def predict(model):
    return model.query("predict", classify="g")["mean"]


def save(path, state):
    fit = MixedModel(fixed="y ~ 1", random="~ g").fit(
        data={"y": [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14], "g": list("AAABBBCCCDDD")},
    )
    if state:
        state.write_bytes(fit.to_n4me())
    manifest = {
        "schema": "nirs4all.n4a.container.v1",
        "schema_version": 1,
        "minimum_reader_version": 1,
        "container_id": "archive:methods:mixed",
        "required_features": [],
        "physical_profile": "zip-stored.v1",
        "members": [{"path": MEMBER, "byte_length": 0, "sha256": "0" * 64}],
        "artifacts": [
            {
                "id": "mixed",
                "kind": "attachment",
                "owner": "n4m",
                "content_type": {"id": "n4m.estimator", "version": 1},
                "identity": {
                    "owner": "n4m",
                    "schema": "n4m.estimator",
                    "schema_version": 1,
                    "fingerprint_profile": "n4m.n4me.sha256",
                    "fingerprint": hashlib.sha256(fit.to_n4me()).hexdigest(),
                },
                "storage": {
                    "kind": "embedded",
                    "root_member": MEMBER,
                    "member_paths": [MEMBER],
                },
                "requirements": None,
            }
        ],
        "links": [],
        "entrypoints": [],
    }
    write_n4a_file(path, json.dumps(manifest), [(MEMBER, fit.to_n4me())])
    np.save(path.with_suffix(".npy"), predict(fit))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--state",
        type=Path,
        help="write the N4M_MIXED_STATE sample used by all five role suites",
    )
    parser.add_argument("--read", type=Path, help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.read is None:
        with tempfile.TemporaryDirectory() as work:
            archive = Path(work) / "mixed.n4a"
            save(archive, options.state)
            subprocess.run([sys.executable, __file__, "--read", archive], check=True)
    else:
        archive = options.read
        with open_n4a_file(archive) as reader:
            model = MixedModel.from_n4me(reader.member(MEMBER))
            assert (
                predict(model).tobytes()
                == np.load(archive.with_suffix(".npy")).tobytes()
            )
            print("Core container and Methods replay passed")
