"""Write everything Bhumi has for a source into one self-describing HDF5 file.

A release supplies the contents (``Release.export_contents``); this module only
knows how to write them:

* **Tables** (raw ``pyarrow`` rows from a release's data files) become a group
  with one dataset per column. Each dataset carries the column's
  ``description`` and ``unit`` (from the data files' own metadata).
* **Mappings** (Bhumi's derived quantities) become groups of scalar or array
  datasets; nested dicts become subgroups and lists of records become
  column datasets.

Values are written at full precision: integers stay integers unless the
column contains nulls (then float with NaN, flagged by a ``nulls_as_nan``
attribute), and fixed-length list columns become 2D arrays.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, field
from typing import Any

import h5py
import numpy as np
import pyarrow as pa

STRING = h5py.string_dtype("utf-8")


@dataclass
class ExportItem:
    """One group of the output file."""

    data: pa.Table | dict[str, Any]
    field_info: dict[str, tuple[str, str | None]] = field(default_factory=dict)
    attrs: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Columns
# ---------------------------------------------------------------------------


def _scalar_array(values: list, arrow_type: pa.DataType) -> tuple[np.ndarray, bool]:
    """numpy array for scalar values; returns (array, nulls_as_nan)."""
    has_null = any(v is None for v in values)
    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return np.array(["" if v is None else v for v in values], dtype=object), False
    if pa.types.is_boolean(arrow_type) and not has_null:
        return np.array(values, dtype=bool), False
    if pa.types.is_integer(arrow_type) and not has_null:
        return np.array(values, dtype=np.int64), False
    if pa.types.is_integer(arrow_type) or pa.types.is_boolean(arrow_type):
        arr = np.array([np.nan if v is None else float(v) for v in values], dtype=float)
        return arr, True
    if pa.types.is_floating(arrow_type) or pa.types.is_decimal(arrow_type):
        # Keep the native precision (float32 stays float32)
        dtype = np.float32 if arrow_type == pa.float32() else np.float64
        arr = np.array([np.nan if v is None else v for v in values], dtype=dtype)
        return arr, False
    # Anything else (timestamps, binary, …): text
    return np.array(["" if v is None else str(v) for v in values], dtype=object), False


def _list_value_type(arrow_type: pa.DataType) -> pa.DataType | None:
    if (
        pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
        or pa.types.is_fixed_size_list(arrow_type)
    ):
        return arrow_type.value_type
    return None


def write_column(group: h5py.Group, name: str, values: list, arrow_type: pa.DataType):
    """Write one column (a Python list of row values) as a dataset."""
    value_type = _list_value_type(arrow_type)
    if value_type is None:
        arr, nulls = _scalar_array(values, arrow_type)
        ds = group.create_dataset(
            name, data=arr, dtype=STRING if arr.dtype == object else None
        )
        if nulls:
            ds.attrs["nulls_as_nan"] = True
        return ds

    # List column
    if pa.types.is_string(value_type) or pa.types.is_large_string(value_type):
        text = [json.dumps(v) if v is not None else "" for v in values]
        ds = group.create_dataset(name, data=np.array(text, dtype=object), dtype=STRING)
        ds.attrs["encoding"] = "JSON list of strings per row"
        return ds
    rows = [
        _scalar_array(list(v), value_type) if v is not None else None for v in values
    ]
    lengths = {len(r[0]) for r in rows if r is not None}
    nulls = any(r is not None and r[1] for r in rows)
    if (
        len(lengths) == 1
        and all(r is not None for r in rows)
        and next(iter(lengths)) > 0
    ):
        # Fixed length: 2D array; promote to float if any row needed NaNs
        dtype = float if nulls else rows[0][0].dtype
        data = np.vstack([r[0].astype(dtype) for r in rows])
        ds = group.create_dataset(name, data=data)
    else:
        # Ragged: variable-length rows (float, so missing rows are empty)
        dtype = (
            float
            if nulls
            else (rows[0][0].dtype if rows and rows[0] is not None else float)
        )
        vlen = h5py.vlen_dtype(np.dtype(dtype))
        data = np.empty(len(rows), dtype=object)
        for i, r in enumerate(rows):
            data[i] = r[0].astype(dtype) if r is not None else np.array([], dtype=dtype)
        ds = group.create_dataset(name, data=data, dtype=vlen)
    if nulls:
        ds.attrs["nulls_as_nan"] = True
    return ds


def write_table(
    group: h5py.Group,
    table: pa.Table,
    field_info: dict[str, tuple[str, str | None]] | None = None,
) -> None:
    """One dataset per column, annotated with description and unit."""
    field_info = field_info or {}
    for name in table.column_names:
        ds = write_column(
            group, name, table[name].to_pylist(), table.schema.field(name).type
        )
        desc, unit = field_info.get(name, ("", None))
        if desc:
            ds.attrs["description"] = desc
        if unit:
            ds.attrs["unit"] = unit
    group.attrs["n_rows"] = table.num_rows


# ---------------------------------------------------------------------------
# Mappings (derived quantities)
# ---------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    """Markup/str subclasses → str; numpy scalars → Python."""
    if isinstance(value, str):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_mapping(group: h5py.Group, mapping: dict[str, Any]) -> None:
    """Scalars/arrays as datasets; dicts as subgroups; record lists as columns."""
    for key, value in mapping.items():
        value = _plain(value)
        if value is None:
            continue
        if isinstance(value, dict):
            write_mapping(group.create_group(key), value)
        elif (
            isinstance(value, list)
            and value
            and all(isinstance(v, dict) for v in value)
        ):
            records = [{k: _plain(v) for k, v in r.items()} for r in value]
            write_table(group.create_group(key), pa.Table.from_pylist(records))
        elif isinstance(value, (list, tuple, np.ndarray)):
            arr = np.asarray(value)
            if arr.dtype == object or arr.dtype.kind == "U":
                group.create_dataset(key, data=arr.astype(object), dtype=STRING)
            else:
                group.create_dataset(key, data=arr)
        elif isinstance(value, str):
            group.create_dataset(key, data=value, dtype=STRING)
        else:
            group.create_dataset(key, data=value)


# ---------------------------------------------------------------------------
# File
# ---------------------------------------------------------------------------


def build_hdf5(root_attrs: dict[str, Any], items: dict[str, ExportItem]) -> bytes:
    """The complete file, in memory, from a release's export contents."""
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        for k, v in root_attrs.items():
            f.attrs[k] = _plain(v)
        for path, item in items.items():
            group = f.require_group(path)
            if isinstance(item.data, pa.Table):
                write_table(group, item.data, item.field_info)
            else:
                write_mapping(group, item.data)
            for k, v in item.attrs.items():
                group.attrs[k] = _plain(v)
    return buf.getvalue()
