#!/usr/bin/env python3
"""Generate the compiled estimator manifest from catalog `estimator` blocks.

The catalog entry is the authoring source; the generated C++ table is the
runtime authority exposed by `n4m_method_*` introspection.

    python catalog/scripts/generate_estimator_manifest.py --write
    python catalog/scripts/generate_estimator_manifest.py --check
"""

from __future__ import annotations

import argparse
import math
import sys
from typing import Any

from catalog_loader import METHODS_DIR, REPO, load_yaml_file

OUTPUT = REPO / "cpp" / "src" / "core" / "estimator" / "generated_manifest.inc"
FACTORIES = REPO / "cpp" / "src" / "core" / "estimator" / "generated_factories.hpp"

ROLES = {
    "transformer": "N4M_ROLE_TRANSFORMER",
    "regressor": "N4M_ROLE_REGRESSOR",
    "classifier": "N4M_ROLE_CLASSIFIER",
    "selector": "N4M_ROLE_SELECTOR",
    "sample_filter": "N4M_ROLE_SAMPLE_FILTER",
}
# A procedure has exactly one of these roles.
PROCEDURE_ROLES = {
    "splitter": "N4M_ROLE_SPLITTER",
    "augmenter": "N4M_ROLE_AUGMENTER",
    "generic": "N4M_ROLE_GENERIC",
}
KINDS = {"estimator": "N4M_METHOD_ESTIMATOR", "procedure": "N4M_METHOD_PROCEDURE"}
INPUTS = [
    "y",
    "labels",
    "sample_weight",
    "groups",
    "feature_groups",
    "blocks",
    "axis",
    "target_domain",
    "fold_ids",
    "external_parameter",
    "draws",
]
REQUIREMENTS = {
    "none": "N4M_INPUT_NONE",
    "optional": "N4M_INPUT_OPTIONAL",
    "required": "N4M_INPUT_REQUIRED",
}
PARAM_TYPES = {
    "int": "N4M_METHOD_PARAM_INT",
    "double": "N4M_METHOD_PARAM_DOUBLE",
    "bool": "N4M_METHOD_PARAM_BOOL",
    "enum": "N4M_METHOD_PARAM_ENUM",
    "int_array": "N4M_METHOD_PARAM_INT_ARRAY",
    "double_array": "N4M_METHOD_PARAM_DOUBLE_ARRAY",
}
INT_TYPES = {"int", "bool", "enum", "int_array"}


class ManifestError(ValueError):
    pass


def inline_list(value: Any) -> list[str]:
    """Parse the catalog parser's `[a, b]` scalar into a list of strings."""
    if isinstance(value, list):
        return [str(v) for v in value]
    text = str(value).strip()
    if not (text.startswith("[") and text.endswith("]")):
        return [text]
    body = text[1:-1].strip()
    return [item.strip().strip('"') for item in body.split(",")] if body else []


def c_ident(text: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in text)


def c_string(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def c_double(value: float) -> str:
    if math.isnan(value):
        return "kNaN"
    return repr(float(value))


def parse_param(method_id: str, raw: dict[str, Any]) -> dict[str, Any]:
    name = str(raw.get("name", ""))
    ptype = str(raw.get("type", ""))
    if not name or ptype not in PARAM_TYPES:
        raise ManifestError(f"{method_id}: invalid param {raw!r}")
    choices = inline_list(raw["choices"]) if "choices" in raw else []
    if (ptype == "enum") != bool(choices):
        raise ManifestError(
            f"{method_id}.{name}: enum params need choices, others must not have them"
        )
    default: list[Any] | None = None
    if "default" in raw:
        values = (
            inline_list(raw["default"])
            if ptype.endswith("_array")
            else [str(raw["default"]).strip('"')]
        )
        if ptype == "bool":
            if values[0] not in ("true", "false", "True", "False"):
                raise ManifestError(
                    f"{method_id}.{name}: bool default must be true/false"
                )
            default = [1 if values[0] in ("true", "True") else 0]
        elif ptype == "enum":
            if values[0] not in choices:
                raise ManifestError(
                    f"{method_id}.{name}: default {values[0]!r} not in choices"
                )
            default = [choices.index(values[0])]
        elif ptype in INT_TYPES:
            default = [int(v) for v in values]
        else:
            default = [float(v) for v in values]
    lo = float(raw["min"]) if "min" in raw else math.nan
    hi = float(raw["max"]) if "max" in raw else math.nan
    if default is not None and ptype in ("int", "double"):
        v = default[0]
        if (not math.isnan(lo) and v < lo) or (not math.isnan(hi) and v > hi):
            raise ManifestError(f"{method_id}.{name}: default {v} outside [{lo}, {hi}]")
    optional = flag(method_id, name, raw, "optional")
    # N4ME omits an optional enum at its default (core/estimator/n4me.cpp).
    if optional and (default is None or ptype not in ("int", "double", "enum")):
        raise ManifestError(
            f"{method_id}.{name}: an optional param is a scalar with the default the core uses when unset"
        )
    # N4ME also omits an elided scalar at its default: a parameter added
    # after the method's first release, so earlier states import unchanged.
    elided = flag(method_id, name, raw, "elided")
    if elided and not (
        ptype in ("int", "enum", "bool", "double") and default is not None and len(default) == 1
        or ptype == "int_array" and default == []
    ):
        raise ManifestError(
            f"{method_id}.{name}: an elided param needs a scalar or empty integer array default"
        )
    return {
        "name": name,
        "type": ptype,
        "default": default,
        "min": lo,
        "max": hi,
        "choices": choices,
        "optional": optional,
        "recorded": flag(method_id, name, raw, "recorded"),
        "elided": elided,
        "active_when": raw.get("active_when"),
    }


def parse_condition(
    method_id: str, raw: Any, inputs: dict[str, Any], params: list[dict[str, Any]]
) -> dict[str, Any]:
    """`required_inputs_when` entry: an optional input required for given values."""
    if not isinstance(raw, dict) or set(raw) != {"input", "parameter", "values"}:
        raise ManifestError(
            f"{method_id}: required_inputs_when entries need input, parameter and values"
        )
    name = str(raw["input"])
    if str(inputs.get(name)) != "optional":
        raise ManifestError(f"{method_id}: conditional input {name!r} must be optional")
    index = next((i for i, p in enumerate(params) if p["name"] == raw["parameter"]), None)
    if index is None or params[index]["type"] not in ("int", "bool", "enum"):
        raise ManifestError(
            f"{method_id}: condition parameter {raw['parameter']!r} must be a declared "
            "int, bool or enum"
        )
    param = params[index]
    labels = inline_list(raw["values"])
    values = []
    for label in labels:
        if param["type"] == "enum" and label in param["choices"]:
            values.append(param["choices"].index(label))
        elif param["type"] == "bool" and label in ("true", "false"):
            values.append(1 if label == "true" else 0)
        elif param["type"] == "int" and label.lstrip("-").isdigit():
            values.append(int(label))
        else:
            raise ManifestError(
                f"{method_id}: invalid condition value {label!r} for {param['name']!r}"
            )
    if not values or len(set(values)) != len(values):
        raise ManifestError(f"{method_id}: condition values must be distinct and non-empty")
    return {"input": INPUTS.index(name), "param": index, "values": values}


def flag(method_id: str, name: str, raw: dict[str, Any], key: str) -> bool:
    value = str(raw.get(key, "false"))
    if value not in ("true", "false", "True", "False"):
        raise ManifestError(f"{method_id}.{name}: {key} must be true/false")
    return value in ("true", "True")


def load_specs() -> list[dict[str, Any]]:
    specs = []
    for path in sorted(METHODS_DIR.glob("*.yaml")):
        doc = load_yaml_file(path)
        block = doc.get("estimator")
        if block is None:
            continue
        method_id = doc["method_id"]
        kind = str(block.get("kind", ""))
        if kind not in KINDS:
            raise ManifestError(
                f"{method_id}: estimator.kind must be one of {sorted(KINDS)}"
            )
        roles = inline_list(block.get("roles", "[]"))
        if kind == "estimator" and (not roles or any(r not in ROLES for r in roles)):
            raise ManifestError(f"{method_id}: invalid roles {roles}")
        if kind == "procedure" and (len(roles) != 1 or roles[0] not in PROCEDURE_ROLES):
            raise ManifestError(
                f"{method_id}: a procedure has one role among {sorted(PROCEDURE_ROLES)}"
            )
        if kind == "procedure" and block.get("state"):
            raise ManifestError(f"{method_id}: procedures keep no state")
        adapter = str(block.get("adapter", ""))
        if not adapter.isidentifier():
            raise ManifestError(f"{method_id}: estimator.adapter must be an identifier")
        inputs = block.get("inputs") or {}
        if not isinstance(inputs, dict) or any(k not in INPUTS for k in inputs):
            raise ManifestError(f"{method_id}: unknown inputs {inputs}")
        if any(str(v) not in REQUIREMENTS for v in inputs.values()):
            raise ManifestError(f"{method_id}: invalid input requirement in {inputs}")
        params = [parse_param(method_id, p) for p in (block.get("params") or [])]
        names = [p["name"] for p in params]
        if len(names) != len(set(names)):
            raise ManifestError(f"{method_id}: duplicate parameter names")
        for p in params:
            p["active_parameter"], p["active_choices"] = -1, 0
            condition = p["active_when"]
            if condition is None:
                continue
            if not isinstance(condition, dict) or set(condition) != {"parameter", "values"}:
                raise ManifestError(f"{method_id}.{p['name']}: active_when needs parameter and values")
            control = condition["parameter"]
            if control not in names or control == p["name"]:
                raise ManifestError(f"{method_id}.{p['name']}: invalid active_when parameter {control!r}")
            index = names.index(control)
            controlling = params[index]
            values = inline_list(condition["values"])
            choices = controlling["choices"]
            if (not choices or len(choices) > 64 or not values or len(set(values)) != len(values)
                or set(values) - set(choices) or controlling["default"] is None
                or controlling["active_when"] is not None or p["default"] is None):
                raise ManifestError(f"{method_id}.{p['name']}: invalid active_when choice list {values!r}")
            p["active_parameter"] = index
            p["active_choices"] = sum(1 << choices.index(v) for v in values)
        conditions = [
            parse_condition(method_id, raw, inputs, params)
            for raw in (block.get("required_inputs_when") or [])
        ]
        specs.append(
            {
                "method_id": method_id,
                "fq_name": doc.get("fq_name", method_id),
                "kind": kind,
                "roles": roles,
                "adapter": adapter,
                "state": str(block.get("state", "")),
                "inputs": {k: str(v) for k, v in inputs.items()},
                "params": params,
                "conditions": conditions,
                "former_ids": [i for i in doc.get("legacy_ids") or [] if i != method_id],
            }
        )
    return specs


def render_factories(specs: list[dict[str, Any]]) -> str:
    kinds: dict[str, set[str]] = {}
    for s in specs:
        kinds.setdefault(s["adapter"], set()).add(s["kind"])
    shared = sorted(a for a, k in kinds.items() if len(k) > 1)
    if shared:
        raise ManifestError(f"adapters used by estimators and procedures: {shared}")
    out = [
        "// Generated by catalog/scripts/generate_estimator_manifest.py. Do not edit.",
        "// Adapter factories and procedure runners named by catalog",
        "// `estimator.adapter` entries.",
        "",
        "#pragma once",
        "",
        "#include <memory>",
        "",
        '#include "core/estimator/spec.hpp"',
        "",
        "namespace n4m::estimator {",
        "",
    ]
    for adapter in sorted(kinds):
        if kinds[adapter] == {"estimator"}:
            out.append(f"std::unique_ptr<Adapter> make_{adapter}(const MethodSpec& spec);")
        else:
            out.append(
                f"n4m_status_t run_{adapter}(n4m_context_t* ctx, const Params& params,"
                " const FitInputs& inputs, n4m_method_result_t** out);"
            )
    out += ["", "}  // namespace n4m::estimator", ""]
    return "\n".join(out)


def render(specs: list[dict[str, Any]]) -> str:
    out = [
        "// Generated by catalog/scripts/generate_estimator_manifest.py. Do not edit.",
        "// Source: catalog/methods/<method_id>.yaml `estimator` blocks.",
        "",
    ]
    for s in specs:
        ident = c_ident(s["method_id"])
        for p in s["params"]:
            if p["default"] is not None:
                ctype = "std::int64_t" if p["type"] in INT_TYPES else "double"
                vals = (
                    ", ".join(
                        str(v) if ctype != "double" else c_double(v)
                        for v in p["default"]
                    )
                    or "0"
                )
                out.append(
                    f"const {ctype} kDefault_{ident}_{p['name']}[] = {{{vals}}};"
                )
            if p["choices"]:
                labels = ", ".join(c_string(c) for c in p["choices"])
                out.append(
                    f"const char* const kChoices_{ident}_{p['name']}[] = {{{labels}}};"
                )
        if s["params"]:
            out.append(f"const ParamSpec kParams_{ident}[] = {{")
            for p in s["params"]:
                d = p["default"]
                is_int = p["type"] in INT_TYPES
                d_int = (
                    f"kDefault_{ident}_{p['name']}"
                    if d is not None and is_int
                    else "nullptr"
                )
                d_dbl = (
                    f"kDefault_{ident}_{p['name']}"
                    if d is not None and not is_int
                    else "nullptr"
                )
                choices = f"kChoices_{ident}_{p['name']}" if p["choices"] else "nullptr"
                out.append(
                    f"    {{{c_string(p['name'])}, {PARAM_TYPES[p['type']]}, {'true' if d is not None else 'false'}, "
                    f"{d_int}, {d_dbl}, {len(d) if d is not None else 0}, {c_double(p['min'])}, "
                    f"{c_double(p['max'])}, {choices}, {len(p['choices'])}, "
                    f"{'true' if p['optional'] else 'false'}, {'true' if p['recorded'] else 'false'}"
                    f"{', true' if p['elided'] and not p['active_choices'] else ''}"
                    + (f", {'true' if p['elided'] else 'false'}, {p['active_parameter']}, "
                       f"UINT64_C({p['active_choices']})" if p["active_choices"] else "")
                    + "},"
                )
            out.append("};")
        if s["conditions"]:
            for k, c in enumerate(s["conditions"]):
                vals = ", ".join(str(v) for v in c["values"])
                out.append(f"const std::int64_t kConditionValues_{ident}_{k}[] = {{{vals}}};")
            out.append(f"const InputCondition kConditions_{ident}[] = {{")
            for k, c in enumerate(s["conditions"]):
                out.append(
                    f"    {{{c['input']}, {c['param']}, kConditionValues_{ident}_{k}, "
                    f"{len(c['values'])}}},"
                )
            out.append("};")
    out.append("")
    out.append("const MethodSpec kMethods[] = {")
    for s in specs:
        ident = c_ident(s["method_id"])
        roles = " | ".join({**ROLES, **PROCEDURE_ROLES}[r] for r in s["roles"])
        inputs = ", ".join(
            REQUIREMENTS[s["inputs"].get(name, "none")] for name in INPUTS
        )
        params = f"kParams_{ident}" if s["params"] else "nullptr"
        entry = (
            f"&make_{s['adapter']}, nullptr"
            if s["kind"] == "estimator"
            else f"nullptr, &run_{s['adapter']}"
        )
        if s["conditions"] or s["former_ids"]:
            entry += (
                f", kConditions_{ident}, {len(s['conditions'])}"
                if s["conditions"]
                else ", nullptr, 0"
            )
        if len(s["former_ids"]) > 1:
            raise ManifestError(f"{s['method_id']}: at most one reused legacy id")
        if s["former_ids"]:
            entry += f", {c_string(s['former_ids'][0])}"
        out.append(
            f"    {{{c_string(s['method_id'])}, {c_string(s['fq_name'])}, {KINDS[s['kind']]}, {roles}, "
            f"{params}, {len(s['params'])}, {{{inputs}}}, {c_string(s['state'])}, {entry}}},"
        )
    out.append("};")
    out.append("")
    return "\n".join(out)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    try:
        specs = load_specs()
        outputs = {OUTPUT: render(specs), FACTORIES: render_factories(specs)}
    except ManifestError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    stale = False
    for path, text in outputs.items():
        if args.write:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            print(f"wrote {path.relative_to(REPO)}")
        elif (path.read_text(encoding="utf-8") if path.exists() else "") != text:
            print(
                f"error: {path.relative_to(REPO)} is stale; rerun with --write",
                file=sys.stderr,
            )
            stale = True
    if not args.write and not stale:
        print("estimator manifest up to date")
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
