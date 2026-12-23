"""Portable ``*_select`` vocabulary of the historical selector C entry points.

The single derivation shared by every binding generator
(``generate_python_roles.py``, ``generate_r_roles.py``,
``generate_js_roles.py``, ``generate_matlab_roles.py``): each portable name
of a ``n4m_feature_selection_*_select`` entry point of the public header
resolves to its catalog selector role, and each C argument to a role
parameter. Bindings fit that role through the generic estimator ABI; none
keeps its own list of names, arguments or defaults.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SELECTOR_HEADER = REPO / "cpp" / "include" / "n4m" / "feature_selection.h"
sys.path.insert(0, str(REPO / "catalog" / "scripts"))

# Fit-result entries holding zero-based feature or interval positions. The
# historical R and MATLAB selector results exposed them 1-based, and the
# portable names keep that convention there; other entries are returned as the
# role emits them.
INDEX_ENTRIES = (
    "selected_indices",
    "selected_intervals",
    "interval_rank",
    "variable_rank",
    "variable_order",
)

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
    ``arguments`` keeps the header order of the C arguments.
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
            if params[matches[0]]["required"]:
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


def legacy_parameters(manifest: dict, spec: dict) -> list[dict]:
    """Positional arguments of one portable name with their role parameter.

    ``n_components`` comes first when the entry point took one, then the C
    arguments in header order. Each entry carries ``name`` (the portable
    argument), ``param`` (the role parameter) and the role parameter's
    ``type``, ``default`` (``None`` when the argument is required) and
    ``choices``. The manifest publishes no default for an optional parameter;
    its default is the catalog one, which the core uses for an unset value
    (seeds: 0).
    """
    from catalog_loader import METHODS_DIR, load_yaml_file

    method = next(m for m in manifest["methods"] if m["method_id"] == spec["method"])
    params = {p["name"]: p for p in method["params"]}
    estimator = load_yaml_file(METHODS_DIR / f"{spec['method']}.yaml")["estimator"]
    catalog = {p["name"]: p.get("default") for p in estimator["params"]}
    pairs = list(spec["arguments"].items())
    if spec["components"]:
        pairs.insert(0, ("n_components", "n_components"))
    return [
        {
            "name": arg,
            "param": param,
            "type": params[param]["type"],
            "default": catalog[param]
            if params[param]["default"] is None and not params[param]["required"]
            else params[param]["default"],
            "choices": tuple(params[param].get("choices") or ()),
        }
        for arg, param in pairs
    ]
