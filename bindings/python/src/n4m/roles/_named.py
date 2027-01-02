# SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
"""Borrow labelled columns and matrices for a single native role call."""

from __future__ import annotations

import ctypes as c
from typing import Any

import numpy as np

from .._types import Dtype, FitInputsV1, MatrixView


class _Named(c.Structure):
    _fields_ = [
        ("struct_size", c.c_uint32),
        ("kind", c.c_int32),
        ("name", c.c_char_p),
        ("matrix", c.POINTER(MatrixView)),
        ("row_ids", c.POINTER(c.c_char_p)),
        ("n_row_ids", c.c_int64),
        ("column_ids", c.POINTER(c.c_char_p)),
        ("n_column_ids", c.c_int64),
    ]


def text_bytes(value: str) -> bytes:
    if not isinstance(value, str) or "\0" in value:
        raise TypeError("expected text without NUL")
    return value.encode()


def _triangle(name: str, value: Any) -> np.ndarray:
    """Entries of a SciPy sparse matrix, given whole or by either triangle."""
    if value.shape[0] != value.shape[1]:
        raise ValueError(f"{name} must be square")
    part = value.tocoo(copy=True)
    part.sum_duplicates()
    row, column, entry = part.row, part.col, part.data
    sides = []
    for first, second, side in (
        (row, column, row > column),
        (column, row, row < column),
    ):
        order = np.lexsort((second[side], first[side]))
        sides.append(
            np.column_stack(
                [first[side][order], second[side][order], entry[side][order]]
            )
        )
    lower, upper = sides
    # The two triangles of a computed inverse can differ by roundoff.
    same = lower.shape == upper.shape and (
        np.array_equal(lower[:, :2], upper[:, :2])
        and np.allclose(lower[:, 2], upper[:, 2], rtol=1e-8, equal_nan=True)
    )
    if len(lower) and len(upper) and not same:
        raise ValueError(f"{name} is not symmetric")
    diagonal = row == column
    return np.vstack(
        [
            np.column_stack([row[diagonal], column[diagonal], entry[diagonal]]),
            lower if len(lower) else upper,
        ]
    )


def _labels(values: Any) -> list[bytes]:
    if np.ndim(values) != 1:
        raise ValueError("expected a vector of level ids")
    plain = isinstance(values, np.ndarray) and values.dtype.kind in "iuUO"
    values = values.tolist() if plain else list(values)
    if set(map(type, values)) <= {str} and not any("\0" in value for value in values):
        return [value.encode() for value in values]
    out = []
    for value in values:
        if isinstance(value, (int, np.integer)):
            value = str(value)
        out.append(text_bytes(value))
    return out


def named_inputs(inputs: FitInputsV1, keep: list[Any], *groups: Any) -> None:
    items = []
    for kind, group in enumerate(groups, 1):
        if group is None:
            continue
        for name, value in group.items():
            rows, cols = [], []
            if kind == 1:
                labels = _labels(value)
                declared = getattr(getattr(value, "dtype", None), "categories", None)
                rows = (
                    _labels(declared) if declared is not None else sorted(set(labels))
                )
                codes = {label: i for i, label in enumerate(rows)}
                data = np.fromiter(
                    map(codes.__getitem__, labels), np.int64, len(labels)
                )
            else:
                if kind >= 3:
                    if hasattr(value, "columns"):
                        rows, cols = _labels(value.index), _labels(value.columns)
                    elif isinstance(value, tuple):
                        if len(value) == 3:
                            r, col, value = value
                            cols = _labels(col)
                        else:
                            r, value = value
                        rows = _labels(r)
                        if kind == 5 and hasattr(value, "tocoo"):
                            value = _triangle(name, value)
                if (
                    hasattr(getattr(value, "dtype", None), "categories")
                    or np.asarray(value).dtype.kind not in "iuf"
                ):
                    raise TypeError(f"{name} must be numeric, not a factor")
                data = np.asarray(value, dtype=np.float64)
            if data.ndim == 1:
                data = data.reshape(-1, 1)
            if data.ndim != 2:
                raise ValueError(f"{name} must be a vector or matrix")
            if min(data.strides) <= 0 or not data.flags.aligned:
                data = data.copy()
            view = MatrixView(
                data.ctypes.data,
                *data.shape,
                *(s // 8 for s in data.strides),
                Dtype.I64 if kind == 1 else Dtype.F64,
                0,
            )
            keep.extend((view, data))
            items.append(
                _Named(
                    c.sizeof(_Named),
                    kind,
                    text_bytes(name),
                    c.pointer(view),
                    (c.c_char_p * len(rows))(*rows),
                    len(rows),
                    (c.c_char_p * len(cols))(*cols),
                    len(cols),
                )
            )
    if items:
        array = (_Named * len(items))(*items)
        keep.append(array)
        inputs.named, inputs.n_named = c.addressof(array), len(items)
