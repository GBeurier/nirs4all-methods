# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Receipt schema for the standalone calibration filter checks."""

import hashlib

import numpy as np

from benchmarks.cross_binding.pipeline_qualification import compare_retention

SCHEMA = "direct-retention-cli-receipt-v1"
PORTABLE = "dev-release"
SEALED = "python-sdk-reference"
LIVE = "reference-direct"
CLI = f"cli-cpp-{PORTABLE}"
LINK = "sdk_reference_vs_live_reference"
DIRECT = "direct_vs_live_reference"
RECEIPT = "native-cpp/direct-receipt.json"


def input_digests(fit):
    """Fingerprint the effective binary32 values supplied by the SDK."""
    return {
        key: hashlib.sha256(np.asarray(fit[key], dtype="<f4").tobytes()).hexdigest()
        for key in ("x", "y")
    }


def observation(ids, mask):
    """Build the exact ordered calibration observation for a direct run."""
    if len(mask) != len(ids) or any(type(value) is not bool for value in mask):
        raise ValueError("Invalid calibration mask")
    return {
        "name": "calibration-keep-mask",
        "input_partition": "fit",
        "sample_ids": ids,
        "values": mask,
        "retained_ids": [key for key, keep in zip(ids, mask, strict=True) if keep],
    }


def comparison(kind, left, right, masks):
    outcome = compare_retention(masks[left], masks[right])
    return {
        "comparison_kind": kind,
        "left": left,
        "right": right,
        "metric": "retention_membership",
        "tolerance": 0,
        **outcome,
        "status": "pass" if outcome["passed"] else "fail",
    }
