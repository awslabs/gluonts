# Copyright 2018 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# A copy of the License is located at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# or in the "license" file accompanying this file. This file is distributed
# on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either
# express or implied. See the License for the specific language governing
# permissions and limitations under the License.

from dataclasses import dataclass
from typing import Any, List, Tuple

import numpy as np
import pyarrow as pa


def _is_numpy_primitive(arrow_type: pa.DataType) -> bool:
    return bool(
        pa.types.is_integer(arrow_type)
        or pa.types.is_floating(arrow_type)
        or pa.types.is_boolean(arrow_type)
    )


def _is_list_type(arrow_type: pa.DataType) -> bool:
    return bool(
        pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
        or pa.types.is_fixed_size_list(arrow_type)
    )


def _extract_array(column: Any) -> Any:
    if isinstance(column, pa.ChunkedArray):
        return (
            column.chunk(0)
            if column.num_chunks == 1
            else column.combine_chunks()
        )
    return column


def _decode_nested_primitive_list(arr: pa.Array) -> List[np.ndarray]:
    inner = arr.values
    outer_off = arr.offsets.to_pylist()
    if not outer_off:
        return []

    first_o = outer_off[0]
    last_o = outer_off[-1]
    total_inner = last_o - first_o
    if total_inner == 0:
        # Every row has an empty outer list; preserve np.stack([]) behavior.
        return [np.stack([]) for _ in range(len(outer_off) - 1)]

    # Slice the child array to only the referenced range so single-row and
    # tail-sliced batches do O(len(slice)) work rather than O(total_batch).
    inner_sub = inner.slice(first_o, total_inner)
    values_np = inner_sub.values.to_numpy(zero_copy_only=False)

    if pa.types.is_fixed_size_list(inner_sub.type):
        w = inner_sub.type.list_size
        base = inner_sub.offset * w
        out: List[np.ndarray] = []
        for o0, o1 in zip(outer_off, outer_off[1:]):
            k = o1 - o0
            s0 = base + (o0 - first_o) * w
            out.append(values_np[s0 : s0 + k * w].reshape(k, w))
        return out

    inner_off = inner_sub.offsets.to_pylist()
    inner_off_np = inner_sub.offsets.to_numpy(zero_copy_only=False)
    n_rows = len(outer_off) - 1

    if n_rows == 1:
        k = total_inner
        w = inner_off[1] - inner_off[0]
        if k == 1 or bool(np.all(np.diff(inner_off_np) == w)):
            return [values_np[inner_off[0] : inner_off[-1]].reshape(k, w)]
        return [
            np.stack(
                [values_np[inner_off[j] : inner_off[j + 1]] for j in range(k)]
            )
        ]

    diffs = np.diff(inner_off_np)
    w0 = int(diffs[0])
    if bool(np.all(diffs == w0)):
        return [
            values_np[inner_off[rel0] : inner_off[rel1]].reshape(
                rel1 - rel0, w0
            )
            if rel1 > rel0
            else np.stack([])
            for rel0, rel1 in (
                (outer_off[idx] - first_o, outer_off[idx + 1] - first_o)
                for idx in range(n_rows)
            )
        ]

    out = []
    for o0, o1 in zip(outer_off, outer_off[1:]):
        k = o1 - o0
        if k > 0:
            rel0 = o0 - first_o
            rel1 = o1 - first_o
            w = inner_off[rel0 + 1] - inner_off[rel0]
            if k == 1 or (
                inner_off[rel1] - inner_off[rel0] == k * w
                and bool(np.all(diffs[rel0 : rel1 - 1] == w))
            ):
                out.append(
                    values_np[inner_off[rel0] : inner_off[rel1]].reshape(k, w)
                )
            else:
                out.append(
                    np.stack(
                        [
                            values_np[inner_off[j] : inner_off[j + 1]]
                            for j in range(rel0, rel1)
                        ]
                    )
                )
        else:
            out.append(np.stack([]))
    return out


@dataclass
class ArrowDecoder:
    reshape_columns: List[Tuple[str, str]]

    @classmethod
    def from_schema(cls, schema):
        return cls(
            [
                (column.name[: -len("._np_shape")], column.name)
                for column in schema
                if column.name.endswith("._np_shape")
            ]
        )

    def decode(self, batch, row_number: int):
        return next(self.decode_batch(batch.slice(row_number, 1)))

    def decode_batch(self, batch):
        num_rows = batch.num_rows
        if num_rows == 0:
            return

        if isinstance(batch, pa.RecordBatch):
            raw_cols = [
                (batch.schema.field(i).name, batch.column(i))
                for i in range(batch.num_columns)
            ]
        elif isinstance(batch, pa.Table):
            raw_cols = [
                (
                    batch.schema.field(i).name,
                    _extract_array(batch.column(i)),
                )
                for i in range(batch.num_columns)
            ]
        else:
            for row in batch.to_pandas().to_dict("records"):
                for column_name, shape_column in self.reshape_columns:
                    row[column_name] = row[column_name].reshape(
                        row.pop(shape_column)
                    )
                for name, value in row.items():
                    if type(value) == np.ndarray and value.dtype == object:
                        row[name] = np.stack(value)
                yield row
            return

        reshape_map = dict(self.reshape_columns)
        col_by_name = dict(raw_cols)
        consumed_shape_cols = set()
        col_data = {}
        fallback_reshape = []

        for name, arr in raw_cols:
            t = arr.type
            if (
                _is_list_type(t)
                and arr.null_count == 0
                and arr.values.null_count == 0
                and _is_numpy_primitive(t.value_type)
            ):
                values_np = arr.values.to_numpy(zero_copy_only=False)
                if name in reshape_map:
                    sc_name = reshape_map[name]
                    sc_arr = col_by_name.get(sc_name)
                    if (
                        sc_arr is not None
                        and sc_arr.null_count == 0
                        and sc_arr.values.null_count == 0
                        and _is_list_type(sc_arr.type)
                        and pa.types.is_integer(sc_arr.type.value_type)
                    ):
                        shapes = sc_arr.to_pylist()
                        consumed_shape_cols.add(sc_name)
                        if pa.types.is_fixed_size_list(t):
                            w = t.list_size
                            base = arr.offset * w
                            col_data[name] = [
                                values_np[
                                    base + i * w : base + (i + 1) * w
                                ].reshape(sh)
                                for i, sh in enumerate(shapes)
                            ]
                        else:
                            offsets = arr.offsets.to_pylist()
                            col_data[name] = [
                                values_np[s:e].reshape(sh)
                                for s, e, sh in zip(
                                    offsets, offsets[1:], shapes
                                )
                            ]
                        continue
                    fallback_reshape.append((name, sc_name))
                else:
                    if pa.types.is_fixed_size_list(t):
                        w = t.list_size
                        base = arr.offset * w
                        col_data[name] = [
                            values_np[base + i * w : base + (i + 1) * w]
                            for i in range(num_rows)
                        ]
                    else:
                        offsets = arr.offsets.to_pylist()
                        col_data[name] = [
                            values_np[s:e]
                            for s, e in zip(offsets, offsets[1:])
                        ]
                    continue

            if (
                (pa.types.is_list(t) or pa.types.is_large_list(t))
                and arr.null_count == 0
                and _is_list_type(t.value_type)
                and arr.values.null_count == 0
                and arr.values.values.null_count == 0
                and _is_numpy_primitive(t.value_type.value_type)
            ):
                col_data[name] = _decode_nested_primitive_list(arr)
            elif pa.types.is_timestamp(t) or arr.null_count > 0:
                col_data[name] = arr.to_pandas().tolist()
            else:
                col_data[name] = arr.to_pylist()

        out_names = [
            name for name, _ in raw_cols if name not in consumed_shape_cols
        ]
        decoded_lists = [col_data[name] for name in out_names]

        if fallback_reshape:
            out_index = {name: idx for idx, name in enumerate(out_names)}
            reshape_specs = [
                (out_index[col], col, sc, out_index[sc])
                for col, sc in fallback_reshape
            ]
            for row_vals in zip(*decoded_lists):
                vals_list = list(row_vals)
                for col_idx, col_name, sc_name, sc_idx in reshape_specs:
                    vals_list[col_idx] = vals_list[col_idx].reshape(
                        vals_list[sc_idx]
                    )
                skip = {sc_idx for _, _, _, sc_idx in reshape_specs}
                row = {
                    name: (
                        np.stack(val)
                        if type(val) == np.ndarray and val.dtype == object
                        else val
                    )
                    for idx, (name, val) in enumerate(
                        zip(out_names, vals_list)
                    )
                    if idx not in skip
                }
                yield row
        else:
            for row_vals in zip(*decoded_lists):
                yield dict(zip(out_names, row_vals))
