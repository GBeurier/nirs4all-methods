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
import json
import re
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
    "string": "N4M_METHOD_PARAM_STRING",
    "int_array": "N4M_METHOD_PARAM_INT_ARRAY",
    "double_array": "N4M_METHOD_PARAM_DOUBLE_ARRAY",
}
INT_TYPES = {"int", "bool", "enum", "int_array"}
PRESET_ID = re.compile(r"^[a-z][a-z0-9_]*$")
# The generated parameter that selects a catalog preset (Params::resolved).
PRESET_PARAM = "preset"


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
        elif ptype == "string":
            default = values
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
    # N4ME omits elided scalars and arrays at their defaults.
    elided = flag(method_id, name, raw, "elided")
    if elided and not (
        ptype in ("int", "enum", "bool", "double") and default is not None and len(default) == 1
        or ptype in ("int_array", "double_array") and default == []
    ):
        raise ManifestError(
            f"{method_id}.{name}: an elided param needs a scalar or empty array default"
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
    return {"input": INPUTS.index(name), **parse_predicate(method_id, raw, params)}


def parse_predicate(method_id: str, raw: dict[str, Any], params: list[dict[str, Any]]) -> dict[str, Any]:
    """Resolve a typed condition to its parameter index and integer codes."""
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
    return {"param": index, "values": values}


ALIGNMENTS = ("paired_rows", "independent_rows", "reference_rows", "single_row", "presence_mask")


def parse_alignment(
    method_id: str, block: dict[str, Any], inputs: dict[str, Any], params: list[dict[str, Any]]
) -> list[tuple[int, int, int]]:
    """Compile the target-domain row rules into label, parameter and value mask."""
    key = "target_domain_alignment"
    if (key in block) != (inputs.get("target_domain", "none") != "none"):
        raise ManifestError(f"{method_id}: declare {key} exactly when target_domain is an input")
    if key not in block:
        return []
    raw = block[key]
    if not isinstance(raw, list) or not raw:
        raise ManifestError(f"{method_id}: {key} needs a non-empty list")
    rules = []
    unconditional = False
    for rule in raw:
        if not isinstance(rule, dict) or rule.get("alignment") not in ALIGNMENTS:
            raise ManifestError(f"{method_id}: invalid target-domain alignment {rule!r}")
        label = ALIGNMENTS.index(rule["alignment"])
        if set(rule) == {"alignment"}:
            if unconditional:
                raise ManifestError(f"{method_id}: duplicate unconditional alignment")
            unconditional = True
            rules.append((label, -1, 0))
        elif set(rule) == {"alignment", "parameter", "values"}:
            condition = parse_predicate(method_id, rule, params)
            if any(not 0 <= v < 64 for v in condition["values"]):
                raise ManifestError(f"{method_id}: alignment codes must fit a 64-bit mask")
            rules.append((label, condition["param"], sum(1 << v for v in condition["values"])))
        else:
            raise ManifestError(f"{method_id}: invalid {key} rule {rule!r}")
    return rules


def parse_preset_value(method_id: str, preset: str, param: dict[str, Any], text: str) -> tuple[int, float]:
    """One `name=value` of a preset as (int_value, double_value)."""
    where = f"{method_id}: preset {preset!r} {param['name']}={text}"
    ptype = param["type"]
    if ptype == "enum":
        if text not in param["choices"]:
            raise ManifestError(f"{where}: not one of {param['choices']}")
        return param["choices"].index(text), 0.0
    if ptype == "bool":
        if text not in ("true", "false"):
            raise ManifestError(f"{where}: a bool value is true or false")
        return (1 if text == "true" else 0), 0.0
    lo, hi = param["min"], param["max"]
    if ptype == "int":
        if not re.fullmatch(r"-?[0-9]+", text):
            raise ManifestError(f"{where}: not an integer")
        value: float = int(text)
    else:
        try:
            value = float(text)
        except ValueError:
            raise ManifestError(f"{where}: not a number") from None
        if not math.isfinite(value):
            raise ManifestError(f"{where}: not finite")
    if (not math.isnan(lo) and value < lo) or (not math.isnan(hi) and value > hi):
        raise ManifestError(f"{where}: outside [{lo}, {hi}]")
    return (int(value), 0.0) if ptype == "int" else (0, float(value))


def parse_presets(method_id: str, raw_list: Any, params: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`estimator.presets`: named parameter values that reproduce a published package.

    Each value is `(param_index, int_value, double_value, fixed)`: enum values
    are choice indices and bools 0/1 in `int_value`, doubles in `double_value`.
    """
    if raw_list is None:
        return []
    if not isinstance(raw_list, list):
        raise ManifestError(f"{method_id}: estimator.presets must be a list")
    names = [p["name"] for p in params]
    presets: list[dict[str, Any]] = []
    for raw in raw_list:
        if not isinstance(raw, dict) or set(raw) != {"id", "reference", "fixed", "defaults"}:
            raise ManifestError(f"{method_id}: a preset has exactly id, reference, fixed and defaults")
        preset = str(raw["id"])
        if not PRESET_ID.fullmatch(preset) or preset == "none":
            raise ManifestError(f"{method_id}: invalid preset id {preset!r}")
        if any(p["id"] == preset for p in presets):
            raise ManifestError(f"{method_id}: duplicate preset id {preset!r}")
        reference = str(raw["reference"]).strip()
        if not reference:
            raise ManifestError(f"{method_id}: preset {preset!r} needs a reference")
        values: list[tuple[int, int, float, bool]] = []
        for fixed, key in ((True, "fixed"), (False, "defaults")):
            for item in inline_list(raw[key]):
                name, sep, text = (part.strip() for part in item.partition("="))
                if not sep or name not in names:
                    raise ManifestError(f"{method_id}: preset {preset!r} entry {item!r} names no declared param")
                index = names.index(name)
                param = params[index]
                if (
                    param["type"] not in ("int", "double", "bool", "enum")
                    or param["default"] is None
                    or param["optional"]
                ):
                    raise ManifestError(
                        f"{method_id}: preset {preset!r} sets {name!r}, which is not a scalar "
                        "param with a default"
                    )
                if any(v[0] == index for v in values):
                    raise ManifestError(f"{method_id}: preset {preset!r} sets {name!r} twice")
                int_value, double_value = parse_preset_value(method_id, preset, param, text)
                default = param["default"][0]
                if (double_value if param["type"] == "double" else int_value) == default:
                    raise ManifestError(
                        f"{method_id}: preset {preset!r} sets {name!r} to its catalog default"
                    )
                values.append((index, int_value, double_value, fixed))
        if not values:
            raise ManifestError(f"{method_id}: preset {preset!r} sets no value")
        presets.append({"id": preset, "reference": reference, "values": values})
    return presets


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
        if PRESET_PARAM in names:
            raise ManifestError(f"{method_id}: {PRESET_PARAM!r} is the generated preset parameter")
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
        alignment = parse_alignment(method_id, block, inputs, params)
        unit = block.get("axis_unit_required")
        if unit is not None and (unit != "nm" or inputs.get("axis") != "required"):
            raise ManifestError(f"{method_id}: axis_unit_required needs a required axis in nm")
        outputs = block.get("selection_outputs", [])
        if (
            not isinstance(outputs, list)
            or (outputs and kind != "estimator")
            or any(not isinstance(n, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", n) for n in outputs)
            or len(set(outputs)) != len(outputs)
        ):
            raise ManifestError(f"{method_id}: invalid selection_outputs {outputs!r}")
        # Public descriptors end at the preset selector. The remaining typed
        # slots participate in resolution and N4ME, never in constructor generation.
        public_count = len(params)
        internal = []
        for raw in block.get("internal") or []:
            option = parse_param(method_id, raw)
            if (set(raw) != {"name", "type", "choices", "default"} or option["type"] != "enum"
                    or option["default"] != [0] or option["name"] in names + [PRESET_PARAM]
                    or len(set(option["choices"])) != len(option["choices"])):
                raise ManifestError(f"{method_id}: invalid preset-only enum {raw!r}")
            names.append(option["name"])
            option.update(elided=True, active_parameter=-1, active_choices=0)
            internal.append(option)
        presets = parse_presets(method_id, block.get("presets"), params + internal)
        unused = set(range(public_count, public_count + len(internal)))
        for preset in presets:
            for i, (index, iv, dv, fixed) in enumerate(preset["values"]):
                if index >= public_count:
                    if not fixed:
                        raise ManifestError(f"{method_id}: internal options must be fixed")
                    unused.discard(index)
                    preset["values"][i] = index + 1, iv, dv, fixed
        if unused:
            raise ManifestError(f"{method_id}: unused internal options")
        if presets:
            params.append(
                {
                    "name": PRESET_PARAM,
                    "type": "enum",
                    "choices": ["none", *(p["id"] for p in presets)],
                    "default": [0],
                    "min": math.nan,
                    "max": math.nan,
                    "optional": False,
                    "recorded": False,
                    "elided": True,
                    "active_when": None,
                    "active_parameter": -1,
                    "active_choices": 0,
                }
            )
        params.extend(internal)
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
                "alignment": alignment,
                "axis_unit": unit,
                "selection_outputs": outputs,
                "x_required": str(block.get("x_required", True)).lower() != "false",
                "named_inputs": inline_list(block.get("named_inputs", [])),
                "queries": {name: inline_list(items) for name, items in
                            (block.get("queries") or {}).items()},
                "presets": presets,
                "preset_param": public_count,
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
            if p["default"] is not None and p["type"] != "string":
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
                    if d is not None and not is_int and p["type"] != "string"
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
                    + (f", false, -1, 0, {c_string(d[0])}" if p["type"] == "string" and d else "")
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
        if s["selection_outputs"]:
            names = ", ".join(c_string(name) for name in s["selection_outputs"])
            out.append(f"const char* const kSelectionOutputs_{ident}[] = {{{names}}};")
        if s["alignment"]:
            out.append(f"const AlignmentRule kAlign_{ident}[] = {{")
            for label, param, mask in s["alignment"]:
                out.append(f"    {{{label}, {param}, UINT64_C({mask})}},")
            out.append("};")
        for k, preset in enumerate(s["presets"]):
            values = ", ".join(
                f"{{{index}, INT64_C({int_value}), {c_double(double_value)}, "
                f"{'true' if fixed else 'false'}}}"
                for index, int_value, double_value, fixed in preset["values"]
            )
            out.append(f"const PresetValue kPresetValues_{ident}_{k}[] = {{{values}}};")
        if s["presets"]:
            entries = ", ".join(
                f"{{{c_string(p['id'])}, {c_string(p['reference'])}, kPresetValues_{ident}_{k}, "
                f"{len(p['values'])}}}"
                for k, p in enumerate(s["presets"])
            )
            out.append(f"const PresetSpec kPresets_{ident}[] = {{{entries}}};")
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
        structured = bool(s["named_inputs"] or s["queries"] or not s["x_required"])
        metadata = bool(s["alignment"] or s["axis_unit"] or s["selection_outputs"] or structured)
        if s["conditions"] or s["presets"] or metadata:
            entry += (
                f", kConditions_{ident}, {len(s['conditions'])}"
                if s["conditions"]
                else ", nullptr, 0"
            )
        if s["presets"]:
            entry += f", kPresets_{ident}, {len(s['presets'])}, {s['preset_param']}"
        elif metadata:
            entry += ", nullptr, 0, -1"
        if metadata:
            rules = f"kAlign_{ident}" if s["alignment"] else "nullptr"
            unit = c_string(s["axis_unit"]) if s["axis_unit"] else "nullptr"
            entry += f", {rules}, {len(s['alignment'])}, {unit}"
        if s["selection_outputs"]:
            entry += f", kSelectionOutputs_{ident}, {len(s['selection_outputs'])}"
        elif structured:
            entry += ", nullptr, 0"
        if structured:
            entry += ", " + str(s["x_required"]).lower()
            for field in ("named_inputs", "queries"):
                entry += ", " + (c_string(json.dumps(s[field])) if s[field] else "nullptr")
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
