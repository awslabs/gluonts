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

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from gluonts.dataset.arrow import (
    File,
    ArrowWriter,
    ParquetWriter,
)
from gluonts.dataset.arrow.dec import ArrowDecoder


def assert_equal(left, right):
    for lval, rval in zip(left, right):
        np.testing.assert_equal(lval, rval)


def rand_start():
    year = np.random.randint(low=1900, high=2020)
    month = np.random.randint(low=1, high=13)
    day = np.random.randint(low=1, high=29)
    return f"{year}-{month:02d}-{day:02d}"


def make_data(n: int):
    data = []
    for i in range(n):
        ts_len = np.random.choice([1, 100, 700, 901])
        ts = {
            "start": rand_start(),
            "target": np.random.uniform(size=ts_len).astype(np.float32),
            "feat_dynamic_real": np.random.uniform(size=(3, ts_len)).astype(
                np.float32
            ),
            "feat_static_cat": np.random.randint(
                low=0, high=10, size=7
            ).astype(np.int64),
        }
        data.append(ts)
    return data


@pytest.mark.parametrize(
    "writer",
    [
        ArrowWriter(stream=True, metadata={"freq": "h"}, compression="lz4"),
        ArrowWriter(stream=False, metadata={"freq": "h"}),
        ParquetWriter(metadata={"freq": "h"}),
    ],
)
@pytest.mark.parametrize("flatten_arrays", [True, False])
def test_arrow(writer, flatten_arrays):
    data = make_data(10)
    writer.flatten_arrays = flatten_arrays

    with tempfile.TemporaryDirectory() as path:
        path = Path(path, "data.arrow")

        # create file on disk
        writer.write_to_file(data, path)

        dataset = File.infer(path)

        assert len(data) == len(dataset)
        assert dataset.metadata()["freq"] == "h"

        assert_equal(data, dataset)

        assert_equal(dataset[4], data[4])

        assert len(dataset[:5]) == len(data[:5])
        assert_equal(dataset[:5], data[:5])

        assert len(dataset[10:]) == len(data[10:])
        assert_equal(dataset[10:], data[10:])

        assert len(dataset[3:7]) == len(data[3:7])
        assert_equal(dataset[3:7], data[3:7])

        assert len(dataset[3:7][1:-1]) == len(data[3:7][1:-1])
        assert_equal(dataset[3:7][1:-1], data[3:7][1:-1])


def _decode_pandas_reference(decoder: ArrowDecoder, batch):
    for row in batch.to_pandas().to_dict("records"):
        for column_name, shape_column in decoder.reshape_columns:
            row[column_name] = row[column_name].reshape(row.pop(shape_column))
        for name, value in row.items():
            if type(value) == np.ndarray and value.dtype == object:
                row[name] = np.stack(value)
        yield row


def test_arrow_decoder_columnar_edge_cases():
    rb = pa.record_batch(
        [
            pa.array(["a", "b", "c"], type=pa.string()),
            pa.array(["x", "x", "y"]).dictionary_encode(),
            pa.array([1, None, 3], type=pa.int64()),
            pa.array([True, False, True], type=pa.bool_()),
            pa.array(
                [pd.Timestamp("2020-01-01"), pd.Timestamp("2020-01-02"), None]
            ),
            pa.array(
                [
                    np.array([1.0, 2.0, 3.0], dtype=np.float32),
                    np.array([4.0, 5.0], dtype=np.float32),
                    np.array([], dtype=np.float32),
                ],
                type=pa.list_(pa.float32()),
            ),
            pa.array(
                [
                    np.arange(6, dtype=np.float32),
                    np.arange(4, dtype=np.float32),
                    np.arange(2, dtype=np.float32),
                ],
                type=pa.list_(pa.float32()),
            ),
            pa.array([[2, 3], [2, 2], [1, 2]], type=pa.list_(pa.int64())),
            pa.array(
                [
                    list(np.arange(6, dtype=np.float32).reshape(2, 3)),
                    list(np.arange(4, dtype=np.float32).reshape(2, 2)),
                    list(np.arange(2, dtype=np.float32).reshape(1, 2)),
                ],
                type=pa.list_(pa.list_(pa.float32())),
            ),
            pa.array(
                [
                    list(np.arange(12, dtype=np.float64).reshape(2, 6)),
                    list(np.arange(10, dtype=np.float64).reshape(2, 5)),
                    list(np.arange(4, dtype=np.float64).reshape(1, 4)),
                ],
                type=pa.list_(pa.large_list(pa.float64())),
            ),
            pa.array(
                [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
                type=pa.list_(pa.int64(), 3),
            ),
        ],
        names=[
            "str_col",
            "dict_col",
            "opt_int",
            "bool_col",
            "ts_col",
            "arr1d",
            "arr2d",
            "arr2d._np_shape",
            "jagged_nested",
            "ragged_nested",
            "fixed_list",
        ],
    )

    decoder = ArrowDecoder([("arr2d", "arr2d._np_shape")])

    # Empty batch
    assert list(decoder.decode_batch(rb.slice(0, 0))) == []

    # RecordBatch, multi-chunk Table, sliced RecordBatch, and single-row decode
    multi_chunk_table = pa.Table.from_batches(
        [rb.slice(0, 1), rb.slice(1, 1), rb.slice(2, 1)]
    )
    for batch in [
        rb,
        rb.slice(1, 2),
        pa.Table.from_batches([rb]),
        multi_chunk_table,
    ]:
        expected = list(_decode_pandas_reference(decoder, batch))
        actual = list(decoder.decode_batch(batch))
        assert len(actual) == len(expected)
        for exp_row, act_row in zip(expected, actual):
            for key in exp_row:
                if isinstance(exp_row[key], np.ndarray):
                    np.testing.assert_equal(act_row[key], exp_row[key])
                    assert act_row[key].dtype == exp_row[key].dtype
                    assert act_row[key].shape == exp_row[key].shape
                elif pd.isna(exp_row[key]):
                    assert pd.isna(act_row[key])
                else:
                    np.testing.assert_equal(act_row[key], exp_row[key])

    for idx in range(len(rb)):
        exp_row = next(_decode_pandas_reference(decoder, rb.slice(idx, 1)))
        act_row = decoder.decode(rb, idx)
        for key in exp_row:
            if isinstance(exp_row[key], np.ndarray):
                np.testing.assert_equal(act_row[key], exp_row[key])
                assert act_row[key].dtype == exp_row[key].dtype
            elif pd.isna(exp_row[key]):
                assert pd.isna(act_row[key])
            else:
                np.testing.assert_equal(act_row[key], exp_row[key])
