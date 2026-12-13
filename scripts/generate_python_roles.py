#!/usr/bin/env python3
"""Generate ``bindings/python/src/n4m/roles/_generated.py`` from the native manifest.

The manifest is the JSON printed by the built library's CLI
(``n4m_cli --manifest-json``), so the Python classes always mirror the
compiled table: parameters, defaults and roles are never written by hand.
It also writes ``n4m/feature_selection/_legacy_generated.py``: the portable
``*_select`` names of the historical selector C entry points, resolved to
their catalog selector role from the catalog and the public header.

    python scripts/generate_python_roles.py --cli build/dev-release/cpp/cli/n4m_cli
    python scripts/generate_python_roles.py --cli ... --check
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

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
SELECTOR_HEADER = REPO / "cpp" / "include" / "n4m" / "feature_selection.h"
sys.path.insert(0, str(REPO / "catalog" / "scripts"))

ACRONYMS = {
    "osc",
    "pca",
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
            out.append("    ) -> None:")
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
    """Every manifest method (estimators and procedures), by method id."""
    return sorted(manifest["methods"], key=lambda m: m["method_id"])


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


# Arguments of a historical selector entry point that are not role parameters:
# the call context, data views, validation rows, result and array counts.
_LEGACY_SKIP = {"ctx", "X", "Y", "X_val", "Y_val", "out_result"}


def legacy_signatures() -> dict[str, list[tuple[str, str]]]:
    """(type, name) arguments of each n4m_feature_selection_*_select entry point.

    The ABI 2.29 ``_v2`` declaration is used when the header declares one.
    """
    header = re.sub(
        r"/\*.*?\*/", "", SELECTOR_HEADER.read_text(encoding="utf-8"), flags=re.DOTALL
    )
    found: dict[str, list[tuple[str, str]]] = {}
    pattern = r"n4m_feature_selection_(\w+?_select)(_v2)?\s*\(([^;]*?)\)\s*;"
    for name, v2, body in re.findall(pattern, header, flags=re.DOTALL):
        if name in found and not v2:
            continue
        args = []
        for raw in body.split(","):
            words = raw.replace("*", " * ").split()
            args.append((" ".join(words[:-1]), words[-1]))
        found[name] = args
    return found


def legacy_selectors(manifest: dict) -> dict[str, dict]:
    """Portable ``*_select`` name -> catalog selector role and argument mapping.

    A name resolves to the selector role whose catalog entry lists its C
    entry point, else to the selector whose catalog leaf is the name. Each C
    argument maps to the role parameter of the same name, or to the unique
    role parameter ending in ``_<name>``; a config or a leading
    n_components/max_components argument receives the ``n_components``
    convenience argument; an internal-CV plan becomes the role's ``cv``.
    """
    from catalog_loader import METHODS_DIR, load_yaml_file

    methods = {
        m["method_id"]: m for m in manifest["methods"] if "selector" in m["roles"]
    }
    by_symbol: dict[str, str] = {}
    by_leaf: dict[str, str] = {}
    for path in sorted(METHODS_DIR.glob("*.yaml")):
        doc = load_yaml_file(path)
        if doc["method_id"] not in methods:
            continue
        by_leaf[str(doc.get("leaf", ""))] = doc["method_id"]
        for symbol in [*(doc.get("abi_symbols") or []), *(doc.get("c_surface") or [])]:
            by_symbol.setdefault(str(symbol), doc["method_id"])
    out: dict[str, dict] = {}
    for name, args in sorted(legacy_signatures().items()):
        method_id = by_symbol.get(f"n4m_feature_selection_{name}") or by_leaf.get(name)
        if method_id is None:
            raise SystemExit(f"{name}: no catalog selector role")
        params = {p["name"]: p for p in methods[method_id]["params"]}
        names = [arg for _, arg in args]
        first = next(i for i, (_, arg) in enumerate(args) if arg not in _LEGACY_SKIP)
        leading = args[first][1] in {"n_components", "max_components"}
        components = "cfg" in names or leading
        arguments: dict[str, str] = {}
        required: list[str] = []
        for i, (ctype, arg) in enumerate(args):
            if arg in _LEGACY_SKIP or arg in {"cfg", "plan"}:
                continue
            if i == first and leading:
                continue
            if i > 0 and args[i - 1][0].endswith("*") and "double" in args[i - 1][0]:
                continue  # element count of the preceding array argument
            matches = (
                [arg] if arg in params else [p for p in params if p.endswith("_" + arg)]
            )
            if len(matches) != 1:
                raise SystemExit(
                    f"{name}: argument {arg} has no unique {method_id} parameter"
                )
            arguments[arg] = matches[0]
            if params[matches[0]].get("default") is None:
                required.append(arg)
        if components and "n_components" not in params:
            raise SystemExit(f"{name}: {method_id} has no n_components parameter")
        if "plan" in names and "cv" not in params:
            raise SystemExit(f"{name}: {method_id} has no cv parameter for the plan")
        out[name] = {
            "method": method_id,
            "arguments": arguments,
            "required": tuple(required),
            "components": components,
            "plan": "plan" in names,
        }
    return out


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
