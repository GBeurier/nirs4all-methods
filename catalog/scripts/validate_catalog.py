#!/usr/bin/env python3
"""Stdlib-only YAML parser and schema checks for catalog declarations."""

from __future__ import annotations
import json
import re
from typing import Any

# ----------- minimal YAML parser -----------
# Whitespace-significant; no anchors or flow collections.
# Supports top-level scalar:value, indented blocks, list items, and inline
# empty {} / [].
# Sufficient for per-method and subset declarations.


def parse_yaml(text: str) -> Any:
    lines = text.splitlines()
    pos = [0]

    def peek_indent(i: int) -> int:
        s = lines[i]
        return len(s) - len(s.lstrip(" "))

    def skip_blank_and_comments() -> None:
        while pos[0] < len(lines):
            s = lines[pos[0]]
            stripped = s.strip()
            if not stripped or stripped.startswith("#"):
                pos[0] += 1
            else:
                return

    def strip_inline_comment(token: str) -> str:
        # Strip trailing "# ..." but not inside a quoted string.
        # Simple state machine: walk chars, drop everything after the first
        # unquoted '#' preceded by whitespace.
        in_dq = False
        in_sq = False
        prev_ws = True  # start-of-line counts as whitespace boundary
        for i, c in enumerate(token):
            if c == '"' and not in_sq:
                in_dq = not in_dq
            elif c == "'" and not in_dq:
                in_sq = not in_sq
            if c == "#" and not in_dq and not in_sq and prev_ws:
                return token[:i].rstrip()
            prev_ws = c.isspace()
        return token

    def parse_scalar(token: str) -> Any:
        token = strip_inline_comment(token).strip()
        if not token:
            return ""
        if token in ("null", "~"):
            return None
        if token == "true":
            return True
        if token == "false":
            return False
        if token == "[]":
            return []
        if token == "{}":
            return {}
        # quoted string
        if token.startswith('"') and token.endswith('"'):
            try:
                return json.loads(token)
            except json.JSONDecodeError:
                pass
            inner = token[1:-1]
            return inner.replace('\\"', '"').replace("\\\\", "\\")
        if token.startswith("'") and token.endswith("'"):
            inner = token[1:-1]
            return inner
        # block-literal start
        if token == "|":
            return ("__BLOCK_LITERAL__",)
        # integer / float
        try:
            if "." not in token and "e" not in token.lower():
                return int(token)
        except (ValueError, TypeError):
            pass
        try:
            return float(token)
        except (ValueError, TypeError):
            pass
        return token

    def parse_block_literal(base_indent: int) -> str:
        out_lines: list[str] = []
        while pos[0] < len(lines):
            s = lines[pos[0]]
            if not s.strip():
                out_lines.append("")
                pos[0] += 1
                continue
            ind = peek_indent(pos[0])
            if ind <= base_indent:
                break
            out_lines.append(
                s[base_indent + 2 :]
                if ind >= base_indent + 2
                else s[base_indent:].lstrip()
            )
            pos[0] += 1
        return "\n".join(out_lines).rstrip() + "\n"

    def parse_block(parent_indent: int) -> Any:
        skip_blank_and_comments()
        if pos[0] >= len(lines):
            return None
        first = lines[pos[0]]
        ind = peek_indent(pos[0])
        if ind <= parent_indent:
            return None
        stripped = first.lstrip(" ")
        if stripped.startswith("- "):
            return parse_list(ind)
        if ":" in stripped:
            return parse_map(ind)
        # plain scalar?
        pos[0] += 1
        return parse_scalar(stripped)

    def parse_list(indent: int) -> list[Any]:
        out: list[Any] = []
        while True:
            skip_blank_and_comments()
            if pos[0] >= len(lines):
                break
            s = lines[pos[0]]
            ind = peek_indent(pos[0])
            if ind < indent:
                break
            if ind > indent:
                # nested element — shouldn't happen at list root
                pos[0] += 1
                continue
            stripped = s.lstrip(" ")
            if not stripped.startswith("- "):
                break
            rest = stripped[2:]
            if rest.strip() == "":
                # nested mapping/list on next lines
                pos[0] += 1
                child = parse_block(indent + 1)
                out.append(child)
            elif ":" in rest and not (
                rest.strip().startswith('"') or rest.strip().startswith("'")
            ):
                # inline first key of a mapping list item
                # Treat rest as the first mapping line, then collect more keys.
                key, _, val = rest.partition(":")
                key = key.strip()
                val_raw = val.strip()
                inline_value: Any
                if val_raw == "":
                    pos[0] += 1
                    inline_value = parse_block(indent + 1)
                else:
                    pos[0] += 1
                    inline_value = parse_scalar(val_raw)
                # Continue collecting more keys for this mapping at indent+2
                mapping: dict[str, Any] = {key: inline_value}
                child_indent = indent + 2
                while pos[0] < len(lines):
                    skip_blank_and_comments()
                    if pos[0] >= len(lines):
                        break
                    s2 = lines[pos[0]]
                    ind2 = peek_indent(pos[0])
                    if ind2 < child_indent:
                        break
                    if ind2 > child_indent:
                        pos[0] += 1
                        continue
                    stripped2 = s2.lstrip(" ")
                    if stripped2.startswith("- "):
                        break
                    if ":" not in stripped2:
                        break
                    k2, _, v2 = stripped2.partition(":")
                    k2 = k2.strip()
                    v2 = v2.strip()
                    if v2 == "":
                        pos[0] += 1
                        mapping[k2] = parse_block(child_indent)
                    else:
                        pos[0] += 1
                        sc = parse_scalar(v2)
                        if (
                            isinstance(sc, tuple)
                            and sc
                            and sc[0] == "__BLOCK_LITERAL__"
                        ):
                            mapping[k2] = parse_block_literal(child_indent)
                        else:
                            mapping[k2] = sc
                out.append(mapping)
            else:
                # scalar list item
                pos[0] += 1
                out.append(parse_scalar(rest))
        return out

    def parse_map(indent: int) -> dict[str, Any]:
        out: dict[str, Any] = {}
        while True:
            skip_blank_and_comments()
            if pos[0] >= len(lines):
                break
            s = lines[pos[0]]
            ind = peek_indent(pos[0])
            if ind < indent:
                break
            if ind > indent:
                pos[0] += 1
                continue
            stripped = s.lstrip(" ")
            if stripped.startswith("- "):
                break
            if ":" not in stripped:
                break
            key, _, val = stripped.partition(":")
            key = key.strip()
            val_raw = val.strip()
            if val_raw == "":
                pos[0] += 1
                out[key] = parse_block(indent)
            else:
                pos[0] += 1
                sc = parse_scalar(val_raw)
                if isinstance(sc, tuple) and sc and sc[0] == "__BLOCK_LITERAL__":
                    out[key] = parse_block_literal(indent)
                else:
                    out[key] = sc
        return out

    skip_blank_and_comments()
    if pos[0] >= len(lines):
        return None
    first_ind = peek_indent(pos[0])
    stripped = lines[pos[0]].lstrip(" ")
    if stripped.startswith("- "):
        return parse_list(first_ind)
    return parse_map(first_ind)


# ----------- minimal JSON-schema validation -----------
# Covers what we use in method_v1, subset_v1 and bibliography_v1: type, const,
# enum, required, properties, additionalProperties, pattern, items, minItems,
# minLength, oneOf and default. Skips $ref / allOf.


def validate_schema(obj: Any, schema: dict, path: str = "$") -> list[str]:
    errs: list[str] = []
    if "oneOf" in schema:
        branch_errors = [validate_schema(obj, branch, path) for branch in schema["oneOf"]]
        matches = sum(not errors for errors in branch_errors)
        if matches != 1:
            errs.append(f"{path}: must match exactly one oneOf branch (matched {matches})")
    # Type-Match shortcut for nullable
    typ = schema.get("type")
    if typ:
        types = typ if isinstance(typ, list) else [typ]
        type_ok = False
        for t in types:
            if t == "string" and isinstance(obj, str):
                type_ok = True
            if t == "integer" and isinstance(obj, int) and not isinstance(obj, bool):
                type_ok = True
            if (
                t == "number"
                and isinstance(obj, (int, float))
                and not isinstance(obj, bool)
            ):
                type_ok = True
            if t == "boolean" and isinstance(obj, bool):
                type_ok = True
            if t == "null" and obj is None:
                type_ok = True
            if t == "object" and isinstance(obj, dict):
                type_ok = True
            if t == "array" and isinstance(obj, list):
                type_ok = True
        if not type_ok:
            errs.append(f"{path}: type {typ} expected, got {type(obj).__name__}")
            return errs
    if obj is None:
        return errs
    if "const" in schema and obj != schema["const"]:
        errs.append(f"{path}: value {obj!r} does not equal const {schema['const']!r}")
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{path}: value {obj!r} not in enum {schema['enum']}")
    if "pattern" in schema and isinstance(obj, str):
        if not re.search(schema["pattern"], obj):
            errs.append(
                f"{path}: value {obj!r} does not match pattern {schema['pattern']!r}"
            )
    if "minItems" in schema and isinstance(obj, list):
        if len(obj) < schema["minItems"]:
            errs.append(
                f"{path}: array has {len(obj)} items, minItems={schema['minItems']}"
            )
    if "minLength" in schema and isinstance(obj, str):
        if len(obj) < schema["minLength"]:
            errs.append(
                f"{path}: string has length {len(obj)}, minLength={schema['minLength']}"
            )
    if isinstance(obj, dict):
        for req in schema.get("required", []):
            if req not in obj:
                errs.append(f"{path}: required key {req!r} missing")
        if schema.get("additionalProperties") is False:
            for k in obj:
                if k not in schema.get("properties", {}):
                    errs.append(f"{path}: additional property {k!r} not allowed")
        for k, sub in schema.get("properties", {}).items():
            if k in obj:
                errs.extend(validate_schema(obj[k], sub, f"{path}.{k}"))
    if isinstance(obj, list) and "items" in schema:
        for i, item in enumerate(obj):
            errs.extend(validate_schema(item, schema["items"], f"{path}[{i}]"))
    return errs
