#!/usr/bin/env python3
"""Generate ``bindings/python/src/n4m/roles/_generated.py`` from the native manifest.

The manifest is the JSON printed by the built library's CLI
(``n4m_cli --manifest-json``), so the Python classes always mirror the
compiled table: parameters, defaults and roles are never written by hand.
It also writes ``n4m/feature_selection/_legacy_generated.py``: the portable
``*_select`` names of the historical selector C entry points, resolved to
their catalog selector role by ``legacy_selectors.py`` (shared with the R,
JS and MATLAB generators).

    python scripts/generate_python_roles.py --cli build/dev-release/cpp/cli/n4m_cli
    python scripts/generate_python_roles.py --cli ... --check
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# Importable as scripts.generate_python_roles (tests) and runnable as a script.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from legacy_selectors import legacy_selectors

REPO = Path(__file__).resolve().parents[1]
ROLES = REPO / "bindings" / "python" / "src" / "n4m" / "roles"
OUTPUT = ROLES / "_generated.py"
INIT = ROLES / "__init__.py"
LEGACY = (
    REPO
    / "bindings"
    / "python"
    / "src"
    / "n4m"
    / "feature_selection"
    / "_legacy_generated.py"
)

ACRONYMS = {
    "gblup",
    "rkhs",
    "osc",
    "pca",
    "umap",
    "svd",
    "snv",
    "pls",
    "pcr",
    "cppls",
    "mb",
    "mir",
    "ecr",
    "di",
    "simpls",
    "o2pls",
    "opls",
    "spa",
    "vip",
    "uve",
    "cars",
    "scars",
    "ga",
    "pso",
    "vissa",
    "bve",
    "rep",
    "ipw",
    "st",
    "t2",
    "wvc",
    "emcuve",
    "iriv",
    "irf",
    "msc",
    "emsc",
}
CLASS_NAMES = {
    "selection.genomic.marker_qc": "MarkerQC",
    "selection.genomic.ld_prune": "LDPrune",
    "models.specialized.tensor_pls": "NPLS",
    "models.pls.pls_fit_simple": "SimplePLS",
    "selection.bipls": "BiPLS",
    "selection.sipls": "SiPLS",
    "preprocessing.baselines.airpls": "AirPLS",
    "preprocessing.baselines.arpls": "ArPLS",
    "preprocessing.baselines.asls": "AsLS",
    "preprocessing.baselines.beads": "BEADS",
    "preprocessing.baselines.iasls": "IAsLS",
    "preprocessing.baselines.imodpoly": "IModPoly",
    "preprocessing.baselines.modpoly": "ModPoly",
    "preprocessing.baselines.snip": "SNIP",
    "preprocessing.resampling.crop": "CropTransformer",
    "preprocessing.scatter.local_snv": "LSNV",
    "preprocessing.scatter.robust_snv": "RNV",
    "preprocessing.scatter.snv": "SNV",
    "models.classification.pls_da": "PLSDA",
    "models.classification.opls_da": "OPLSDA",
    "models.classification.pls_lda": "PLSLDA",
    "models.classification.pls_qda": "PLSQDA",
    "models.classification.pls_logistic": "PLSLogistic",
    "models.sparse.sparse_pls_da": "SparsePLSDA",
    "preprocessing.alignment.xcorr_align": "CrossCorrelationAlignment",
    "preprocessing.alignment.icoshift_align": "IcoshiftAlignment",
    "preprocessing.alignment.dtw_align": "DynamicTimeWarpingAlignment",
    "preprocessing.alignment.cow_align": "CorrelationOptimizedWarping",
    "preprocessing.baselines.saps": "ScoreAugmentedProjectionStandardization",
    "preprocessing.scatter.correlation_weighted_snv": "CorrelationWeightedSNV",
    "preprocessing.scatter.vsn": "VariableSortingNormalization",
    "preprocessing.resampling.kbins_discretizer": "IntegerKBinsDiscretizer",
    "preprocessing.scaling.baseline": "BaselineCenter",
    "preprocessing.specialized.fck_static": "FCKStaticTransformer",
    "filters.y_outlier": "YOutlierFilter",
    "filters.x_outlier": "XOutlierFilter",
    "filters.high_leverage": "HighLeverageFilter",
    "filters.spectral_quality": "SpectralQualityFilter",
    "filters.variance": "VarianceFilter",
    "filters.correlation": "CorrelationFilter",
    "splitters.binned_strat_group_kfold": "BinnedStratifiedGroupKFold",
    "splitters.kbins_stratified": "KBinsStratified",
    "splitters.kmeans": "KMeans",
    "splitters.split_splitter": "SPlitSplitter",
    "splitters.spxy": "SPXY",
    "splitters.spxy_fold": "SPXYFold",
    "splitters.spxy_g_fold": "SPXYGroupFold",
    "models.pls.kernel": "KernelPLS",
    "models.specialized.gpr_pls": "GPRPLS",
    "models.local.lw_pls": "LWPLS",
    "models.pls.kopls": "KOPLS",
    "models.local.local_ridge": "LocalRidge",
    "models.pls.dynamic_pls": "DynamicPLS",
    "models.specialized.exponential_pls": "ExponentialPLS",
    "models.specialized.koopman_pls": "KoopmanPLS",
    "models.specialized.recursive": "RecursivePLS",
    "models.specialized.missing_aware_nipals": "MissingAwareNIPALS",
    "models.multiblock.so_pls": "SOPLS",
    "models.multiblock.rosa": "ROSA",
    "models.transfer.ds": "DS",
    "models.transfer.pds": "PDS",
    "preprocessing.transfer.slope_bias": "SlopeBiasCorrection",
    "preprocessing.orthogonalization.epo": "EPO",
    "selection.interval": "IntervalGenerator",
    "aom_pop.aom_sweep": "AOMSweep",
    "aom_pop.aom_chain_sweep": "AOMChainSweep",
    "aom_pop.aom_chain_fixed_fit": "AOMFixedCandidate",
    "aom_pop.ridge_global": "AOMRidgeGlobal",
    "aom_pop.aom_pls": "AOMPLS",
    "aom_pop.pop_pls": "POPPLS",
    "aom_pop.aom_pls_da": "AOMPLSDA",
    "aom_pop.aom_ridge_classifier": "AOMRidgeClassifier",
    "aom_pop.robust_hpo": "AOMRobustHPO",
    "aom_pop.ridge_blender": "AOMRidgeBlender",
    "aom_pop.operator_pls_stack": "AOMOperatorPLSStack",
    "aom_pop.calibration": "AOMCalibration",
    "aom_pop.aom_preprocessing": "AOMPreprocessing",
    "aom_pop.ridge_superblock": "AOMRidgeSuperblock",
    "aom_pop.ridge_mkl_superblock": "AOMRidgeMKLSuperblock",
    "aom_pop.ridge_active_superblock": "AOMRidgeActiveSuperblock",
    "aom_pop.aom_pls_superblock": "AOMPLSSuperblock",
    "aom_pop.aom_ridge_pls_superblock": "AOMRidgePLSSuperblock",
    "aom_pop.aom_chain_ridge_pls": "AOMChainRidgePLS",
    "models.heads.pls_glm": "PLSGLM",
    "models.heads.pls_cox": "PLSCox",
}
# Role interface -> Python role base class (docs/abi/estimator_roles.md).
ROLE_BASES = {
    "classifier": "NativeClassifier",
    "regressor": "NativeRegressor",
    "sample_filter": "NativeSampleFilter",
    "splitter": "NativeSplitter",
    "augmenter": "NativeAugmenter",
    "generic": "NativeProcedure",
    "selector": "NativeSelector",
    "transformer": "NativeTransformer",
}


def class_name(method: dict) -> str:
    if method["method_id"] in CLASS_NAMES:
        return CLASS_NAMES[method["method_id"]]
    leaf = method["method_id"].rsplit(".", 1)[-1]
    return "".join(
        t.upper() if t in ACRONYMS else t.capitalize() for t in leaf.split("_")
    )


def literal(value) -> str:
    """Python literal with double-quoted strings (ruff format style)."""
    if value is None or isinstance(value, bool):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(literal(v) for v in value) + "]"
    if isinstance(value, tuple):
        return (
            "("
            + ", ".join(literal(v) for v in value)
            + ("," if len(value) == 1 else "")
            + ")"
        )
    return repr(value)


def default_value(param: dict):
    value = param["default"]
    return tuple(value) if isinstance(value, list) else value


def render(manifest: dict) -> str:
    out = [
        "# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later",
        "# Generated by scripts/generate_python_roles.py from `n4m_cli --manifest-json`.",
        "# Do not edit: parameters, defaults and roles come from the native manifest.",
        f"# Native ABI {manifest['abi']}.",
        '"""Generated scikit-learn classes for the n4m generic estimator roles."""',
        "",
        "from __future__ import annotations",
        "",
        "from typing import ClassVar",
        "",
        "from ._base import {bases}",
    ]
    names = []
    used_bases: set[str] = set()
    for m in role_methods(manifest):
        name = class_name(m)
        names.append(name)
        role_bases = [ROLE_BASES[r] for r in ROLE_BASES if r in m["roles"]]
        missing = set(m["roles"]) - set(ROLE_BASES)
        if missing:
            raise SystemExit(
                f"{m['method_id']}: no Python role base for {sorted(missing)}"
            )
        used_bases.update(role_bases)
        bases = ", ".join(role_bases)
        params = m["params"]

        needed = [k for k, v in m["inputs"].items() if v == "required" and k != "y"]
        out += ["", "", f"class {name}({bases}):"]
        doc = f'    """Native ``{m["method_id"]}`` ({", ".join(m["roles"])}).'
        if needed:
            doc += f"\n\n    Required fit inputs: {', '.join(needed)}.\n    "
        out.append(doc + '"""')
        out.append("")
        out.append(f"    _method_id = {literal(m['method_id'])}")
        if params:
            out.append("    _param_types: ClassVar[dict[str, str]] = {")
            out += [
                f"        {literal(p['name'])}: {literal(p['type'])}," for p in params
            ]
            out.append("    }")
        else:
            out.append("    _param_types: ClassVar[dict[str, str]] = {}")
        enums = [
            (p["name"], tuple(p["choices"])) for p in params if p["type"] == "enum"
        ]
        if enums:
            out.append("    _enum_choices: ClassVar[dict[str, tuple[str, ...]]] = {")
            for key, choices in enums:
                out.append(f"        {literal(key)}: (")
                out += [f"            {literal(c)}," for c in choices]
                out.append("        ),")
            out.append("    }")
        out.append("")
        if params:
            out += ["    def __init__(", "        self,", "        *,"]
            # Array defaults are tuples: immutable, as scikit-learn expects.
            out += [f"        {p['name']}={literal(default_value(p))}," for p in params]
            if any(p["name"] == "y_metric" for p in params):
                out.append("        x_only=False,")
            out.append("    ) -> None:")
            if any(p["name"] == "y_metric" for p in params):
                out += [
                    "        if y_metric is None:",
                    '            raise ValueError("y_metric=None is ambiguous. Use x_only=True for X distances alone.")',
                    "        self.x_only = x_only",
                ]
        else:
            out += ["    def __init__(self) -> None:", "        pass"]
        for p in params:
            out.append(f"        self.{p['name']} = {p['name']}")
    out += (
        ["", "", "__all__ = ["]
        + [f"    {literal(n)}," for n in sorted(names, key=isort_key)]
        + ["]", ""]
    )
    bases_block = "(\n" + "".join(f"    {b},\n" for b in sorted(used_bases)) + ")"
    return "\n".join(out).replace("{bases}", bases_block)


def isort_key(name: str) -> tuple[int, str]:
    """ruff/isort order: CONSTANT_CASE, then CamelCase, then lowercase."""
    return (0 if name.isupper() else 1 if name[0].isupper() else 2, name)


def import_key(name: str) -> tuple[int, str, str]:
    """ruff/isort order inside an import list: by type, then case-insensitive."""
    return (0 if name.isupper() else 1 if name[0].isupper() else 2, name.lower(), name)


def role_methods(manifest: dict) -> list[dict]:
    """Group matrix and labelled constructors, preserving source links within each."""
    return sorted(manifest["methods"], key=lambda m: (bool(m.get("named_inputs")), m["method_id"]))


def render_init(manifest: dict) -> str:
    names = sorted((class_name(m) for m in role_methods(manifest)), key=import_key)
    base_exports = sorted(
        [
            *ROLE_BASES.values(),
            "NativeEstimator",
            "NativeMethod",
            "input_conditions",
            "manifest",
            "method_class",
            "method_info",
        ],
        key=import_key,
    )
    out = [
        "# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later",
        "# Generated by scripts/generate_python_roles.py. Do not edit.",
        '"""Generic native estimator roles.',
        "",
        "Each class wraps one catalog method through the shared ``n4m_estimator_*``",
        "life cycle: fit, out-of-sample transform/predict, and a portable fitted state",
        "(:meth:`NativeEstimator.to_n4me` / :meth:`NativeEstimator.from_n4me`) that the",
        "R and JS/WASM bindings read unchanged. :class:`RolePipeline` chains them into",
        "a native trained recipe.",
        '"""',
        "",
        "# The classes name this module as theirs, so typing.get_type_hints looks here.",
        "from typing import ClassVar  # noqa: F401",
        "",
        "from ._base import (",
        *[f"    {n}," for n in base_exports],
        ")",
        "from ._generated import (",
        *[f"    {n}," for n in names],
        ")",
        "from ._multimodal import MultimodalPipeline",
        "from ._multimodal_classifier import MultimodalClassifierPipeline",
        "from ._pipeline import RolePipeline",
        "",
        "__all__ = [",
        *[
            f"    {literal(n)},"
            for n in sorted(
                [
                    *names,
                    *base_exports,
                    "MultimodalPipeline",
                    "MultimodalClassifierPipeline",
                    "RolePipeline",
                ],
                key=isort_key,
            )
        ],
        "]",
        "",
    ]
    return "\n".join(out)


def render_legacy(manifest: dict) -> str:
    out = [
        "# Generated by scripts/generate_python_roles.py. Do not edit.",
        '"""Portable ``*_select`` names resolved to their catalog selector roles."""',
        "",
        "from __future__ import annotations",
        "",
        "from typing import Any",
        "",
        "# name: (role method id, {portable argument: role parameter},",
        "#        arguments without a published default, n_components applies,",
        "#        internal-CV plan)",
        "LEGACY_SELECTORS: dict[str, tuple[str, dict[str, str], tuple[str, ...], bool, bool]] = {",
    ]
    for name, spec in legacy_selectors(manifest).items():
        out += [
            f"    {literal(name)}: (",
            f"        {literal(spec['method'])},",
            "        {",
            *[
                f"            {literal(k)}: {literal(v)},"
                for k, v in spec["arguments"].items()
            ],
            "        },",
            f"        {literal(spec['required'])},",
            f"        {spec['components']},",
            f"        {spec['plan']},",
            "    ),",
        ]
    out += ["}", "", '__all__: list[Any] = ["LEGACY_SELECTORS"]', ""]
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cli", required=True, type=Path, help="path to the built n4m_cli"
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(
        subprocess.run(
            [str(args.cli), "--manifest-json"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    outputs = {
        OUTPUT: render(manifest),
        INIT: render_init(manifest),
        LEGACY: render_legacy(manifest),
    }
    stale = False
    for path, text in outputs.items():
        if not args.check:
            path.write_text(text, encoding="utf-8")
            print(f"wrote {path.relative_to(REPO)}")
        elif not path.exists() or path.read_text(encoding="utf-8") != text:
            print(
                f"error: {path.relative_to(REPO)} is stale; rerun without --check",
                file=sys.stderr,
            )
            stale = True
    if args.check and not stale:
        print("python roles up to date")
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
