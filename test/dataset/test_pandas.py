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

import io
from typing import Callable, List, Union

import pandas as pd
import numpy as np
import pytest

from gluonts.dataset import pandas
from gluonts.testutil.equality import assert_recursively_equal


@pytest.fixture(params=[pd.date_range, pd.period_range])
def my_series(request):
    idx = request.param("2021-01-01", freq="1D", periods=3)
    series = pd.Series(np.random.normal(size=3), index=idx)
    return series


@pytest.fixture()
def my_dataframe(my_series):
    return my_series.to_frame(name="target")


# elements will be called with my_series fixture, doesn't include long-format
all_formats = [
    lambda series: series,
    lambda series: series.to_frame("target"),
    lambda series: 3 * [series],
    lambda series: 3 * [series.to_frame("target")],
    lambda series: {i: series for i in ["A", "B", "C"]},
    lambda series: {i: series.to_frame("target") for i in ["A", "B", "C"]},
]


@pytest.fixture()
def long_dataframe():
    N, T = 2, 10
    df = pd.DataFrame(index=np.arange(N * T))
    df["time"] = (
        2 * pd.date_range("2021-01-01 00:00", freq="1h", periods=T).to_list()
    )
    df["target"] = np.random.normal(size=(N * T,))
    df["item"] = T * ["A"] + T * ["B"]
    df["stat_cat_1"] = T * [0] + T * [1]
    df["dyn_real_1"] = np.random.normal(size=(N * T,))
    return df


@pytest.fixture
def long_dataset(long_dataframe):  # initialized with dict
    return pandas.PandasDataset.from_long_dataframe(
        dataframe=long_dataframe,
        target="target",
        timestamp="time",
        item_id="item",
        freq="1h",
        feat_dynamic_real=["dyn_real_1"],
    )


@pytest.mark.parametrize("get_data", all_formats)
def test_PandasDataset_init_with_all_formats(get_data, my_series):
    dataset = pandas.PandasDataset(dataframes=get_data(my_series))
    assert len(dataset)
    for i in dataset:
        assert isinstance(i, dict)


def test_LongDataFrameDataset_iter(long_dataset):
    for i in long_dataset:
        assert isinstance(i, dict)
        assert "start" in i
        assert "target" in i
        assert "feat_dynamic_real" in i


def test_LongDataFrameDataset_len(long_dataset):
    assert len(long_dataset) == 2


def test_is_uniform_2H():
    timestamps = ["2021-01-01 00:00", "2021-01-01 02:00", "2021-01-01 04:00"]
    assert pandas.is_uniform(pd.DatetimeIndex(timestamps).to_period("2h"))


@pytest.mark.parametrize(
    "timestamps",
    [
        ["2021-01-01 00:00", "2021-01-01 02:00", "2021-01-01 02:00"],
        ["2021-01-01 00:00", "2021-01-01 02:00", "2021-01-01 03:00"],
        ["2021-01-01 04:00", "2021-01-01 02:00", "2021-01-01 00:00"],
    ],
)
def test_is_uniform_2H_fail(timestamps):
    assert not pandas.is_uniform(pd.DatetimeIndex(timestamps).to_period("2h"))


def test_infer_period(my_dataframe):
    ds = pandas.PandasDataset(my_dataframe, target="target", freq="1D")
    for entry in ds:
        assert entry["start"] == pd.Period("2021-01-01", freq="1D")


def test_infer_period2(my_dataframe):
    dfs = {"A": my_dataframe, "B": my_dataframe}
    ds = pandas.PandasDataset(dfs, target="target", freq="1D")
    for entry in ds:
        assert entry["start"] == pd.Period("2021-01-01", freq="1D")


@pytest.mark.parametrize(
    "freq, expected",
    [
        ("ME", "M"),
        ("2ME", "2M"),
        ("MS", "M"),
        ("BME", "M"),
        ("BMS", "M"),
        ("QE", "Q-DEC"),
        ("QE-NOV", "Q-NOV"),
        ("QS", "Q-SEP"),
        ("QS-OCT", "Q-SEP"),
        ("QS-NOV", "Q-OCT"),
        ("BQE", "Q-DEC"),
        ("BQS", "Q-SEP"),
        ("YE", "Y-DEC"),
        ("YE-JUN", "Y-JUN"),
        ("YS", "Y-DEC"),
        ("YS-JUL", "Y-JUN"),
        ("BYE", "Y-DEC"),
        ("BYS", "Y-DEC"),
        ("W", "W-SUN"),
        ("W-WED", "W-WED"),
        ("B", "B"),
        ("D", "D"),
        ("h", "h"),
    ],
)
def test_infer_freq(freq, expected):
    index = pd.date_range("2020-01-01", periods=6, freq=freq)
    assert pandas.infer_freq(index) == expected

    df = pd.DataFrame({"target": np.arange(6.0)}, index=index)
    entry = next(iter(pandas.PandasDataset(df, target="target")))
    assert entry["start"].freqstr == expected


def test_infer_freq_unsorted():
    index = pd.DatetimeIndex(["2021-01-03", "2021-01-01", "2021-01-02"])
    assert pandas.infer_freq(index) == "D"


def test_infer_freq_irregular():
    index = pd.DatetimeIndex(["2021-01-01", "2021-01-02", "2021-01-05"])
    with pytest.raises(ValueError, match="pass `freq`"):
        pandas.infer_freq(index)


def test_long_csv_3M():
    data = (
        "timestamp,item_id,target,static_feat\n"
        "2021-03,0,102,A\n"
        "2022-07,1,138,B\n"
        "2021-06,0,103,A\n"
        "2021-11,2,227,C\n"
        "2021-09,0,102,A\n"
        "2021-12,0,99,A\n"
        "2022-01,1,148,B\n"
        "2022-05,2,229,C\n"
        "2021-04,1,134,B\n"
        "2022-04,1,117,B\n"
        "2021-02,2,212,C\n"
        "2021-05,2,225,C\n"
        "2021-07,1,151,B\n"
        "2021-08,2,221,C\n"
        "2022-02,2,230,C\n"
        "2021-10,1,144,B\n"
    )

    expected_entries = [
        {
            "start": pd.Period("2021-03", freq="3M"),
            "item_id": 0,
            "feat_static_cat": np.array([0]),
            "target": np.array([102, 103, 102, 99]),
        },
        {
            "start": pd.Period("2021-04", freq="3M"),
            "item_id": 1,
            "feat_static_cat": np.array([1]),
            "target": np.array([134, 151, 144, 148, 117, 138]),
        },
        {
            "start": pd.Period("2021-02", freq="3M"),
            "item_id": 2,
            "feat_static_cat": np.array([2]),
            "target": np.array([212, 225, 221, 227, 230, 229]),
        },
    ]

    datasets = []

    with io.StringIO(data) as fp:
        df_long = pd.read_csv(fp)
        df_long["static_feat"] = df_long["static_feat"].astype("category")
        datasets.append(
            pandas.PandasDataset.from_long_dataframe(
                df_long,
                target="target",
                item_id="item_id",
                timestamp="timestamp",
                freq="3M",
                static_feature_columns=["static_feat"],
            )
        )

    with io.StringIO(data) as fp:
        df_long = pd.read_csv(fp, index_col="timestamp")
        df_long["static_feat"] = df_long["static_feat"].astype("category")
        datasets.append(
            pandas.PandasDataset.from_long_dataframe(
                df_long,
                target="target",
                item_id="item_id",
                freq="3M",
                static_feature_columns=["static_feat"],
            )
        )

    for ds in datasets:
        assert ds.static_cardinalities == np.array([3])
        assert isinstance(str(ds), str)
        for entry, expected_entry in zip(ds, expected_entries):
            assert entry["start"].freqstr == "3M"
            assert entry["start"] == expected_entry["start"]
            assert entry["item_id"] == expected_entry["item_id"]
            assert (
                entry["feat_static_cat"] == expected_entry["feat_static_cat"]
            )
            assert np.allclose(entry["target"], expected_entry["target"])


def _testcase_series(freq: str, index_type: Callable, dtype=np.float32):
    series = [
        pd.Series(
            np.arange(10, dtype=dtype),
            index_type("2021-01-01 00:00:00", periods=10, freq=freq),
        ),
        pd.Series(
            np.arange(20, dtype=dtype),
            index_type("2021-01-02 00:00:00", periods=20, freq=freq),
        ),
        pd.Series(
            np.arange(30, dtype=dtype),
            index_type("2021-01-03 00:00:00", periods=30, freq=freq),
        ),
    ]

    dataset = pandas.PandasDataset(series)

    expected_entries = [
        {
            "start": pd.Period(s.index[0], freq=freq),
            "target": s.values,
        }
        for s in series
    ]

    return dataset, expected_entries


def _testcase_dataframes_without_index(
    freq: str,
    target: Union[str, List[str]],
    feat_dynamic_real: List[str],
    dtype=np.float32,
):
    dataframes = [
        pd.DataFrame.from_dict(
            {
                "timestamp": pd.period_range(
                    "2021-01-01 00:00:00", periods=10, freq=freq
                )
                .map(str)
                .to_list(),
                "A": 1 + np.arange(10, dtype=dtype),
                "B": 2 + np.arange(10, dtype=dtype),
                "C": 3 + np.arange(10, dtype=dtype),
            }
        ),
        pd.DataFrame.from_dict(
            {
                "timestamp": pd.period_range(
                    "2021-01-02 00:00:00", periods=20, freq=freq
                )
                .map(str)
                .to_list(),
                "A": 1 + np.arange(20, dtype=dtype),
                "B": 2 + np.arange(20, dtype=dtype),
                "C": 3 + np.arange(20, dtype=dtype),
            }
        ),
        pd.DataFrame.from_dict(
            {
                "timestamp": pd.period_range(
                    "2021-01-03 00:00:00", periods=30, freq=freq
                )
                .map(str)
                .to_list(),
                "A": 1 + np.arange(30, dtype=dtype),
                "B": 2 + np.arange(30, dtype=dtype),
                "C": 3 + np.arange(30, dtype=dtype),
            }
        ),
    ]

    dataset = pandas.PandasDataset(
        dataframes,
        timestamp="timestamp",
        freq=freq,
        target=target,
        feat_dynamic_real=feat_dynamic_real,
    )

    expected_entries = [
        {
            "start": pd.Period(df["timestamp"][0], freq=freq),
            "target": df[target].values.transpose(),
            "feat_dynamic_real": df[feat_dynamic_real].values.transpose(),
        }
        for df in dataframes
    ]

    return dataset, expected_entries


def _testcase_dataframes_with_index(
    freq: str,
    index_type: Callable,
    target: Union[str, List[str]],
    feat_dynamic_real: List[str],
    dtype=np.float32,
):
    dataframes = [
        pd.DataFrame.from_dict(
            {
                "timestamp": index_type(
                    "2021-01-01 00:00:00", periods=10, freq=freq
                ),
                "A": 1 + np.arange(10, dtype=dtype),
                "B": 2 + np.arange(10, dtype=dtype),
                "C": 3 + np.arange(10, dtype=dtype),
            }
        ).set_index("timestamp"),
        pd.DataFrame.from_dict(
            {
                "timestamp": index_type(
                    "2021-01-02 00:00:00", periods=20, freq=freq
                ),
                "A": 1 + np.arange(20, dtype=dtype),
                "B": 2 + np.arange(20, dtype=dtype),
                "C": 3 + np.arange(20, dtype=dtype),
            }
        ).set_index("timestamp"),
        pd.DataFrame.from_dict(
            {
                "timestamp": index_type(
                    "2021-01-03 00:00:00", periods=30, freq=freq
                ),
                "A": 1 + np.arange(30, dtype=dtype),
                "B": 2 + np.arange(30, dtype=dtype),
                "C": 3 + np.arange(30, dtype=dtype),
            }
        ).set_index("timestamp"),
    ]

    print(type(dataframes[0].index))

    dataset = pandas.PandasDataset(
        dataframes,
        target=target,
        feat_dynamic_real=feat_dynamic_real,
    )

    expected_entries = [
        {
            "start": pd.Period(df.index[0], freq=freq),
            "target": df[target].values.transpose(),
            "feat_dynamic_real": df[feat_dynamic_real].values.transpose(),
        }
        for df in dataframes
    ]

    return dataset, expected_entries


@pytest.mark.parametrize(
    "dataset, expected_entries",
    [
        _testcase_series(freq="D", index_type=pd.period_range),
        _testcase_series(freq="h", index_type=pd.date_range),
        _testcase_dataframes_without_index(
            freq="D",
            target="A",
            feat_dynamic_real=["B", "C"],
        ),
        _testcase_dataframes_without_index(
            freq="h",
            target=["A", "B"],
            feat_dynamic_real=["C"],
        ),
        _testcase_dataframes_with_index(
            freq="D",
            index_type=pd.period_range,
            target="A",
            feat_dynamic_real=["B", "C"],
        ),
        _testcase_dataframes_with_index(
            freq="h",
            index_type=pd.date_range,
            target=["A", "B"],
            feat_dynamic_real=["C"],
        ),
    ],
)
def test_pandas_dataset_cases(dataset, expected_entries):
    for entry, expected_entry in zip(dataset, expected_entries):
        assert_recursively_equal(entry, expected_entry)


def test_from_long_dataframe_does_not_mutate_caller_index():
    """
    Regression test for GH-3263.

    ``PandasDataset.from_long_dataframe`` used to rebind the caller's
    ``DataFrame.index`` in-place when ``timestamp`` was provided or when
    the existing index was not a ``DatetimeIndex``. That side-effect
    silently broke any caller that iterated over the same DataFrame
    afterwards. The constructor should now leave the caller's
    DataFrame untouched.
    """
    N, T = 2, 5
    timestamps = pd.date_range("2021-01-01", periods=T, freq="1D").to_list()
    df = pd.DataFrame(
        {
            "time": 2 * timestamps,
            "target": np.arange(N * T, dtype=float),
            "item": T * ["A"] + T * ["B"],
        }
    )
    # Caller-visible state we expect to be preserved verbatim.
    original_index = df.index.copy()
    original_columns = list(df.columns)
    original_values = df.values.copy()

    pandas.PandasDataset.from_long_dataframe(
        df, item_id="item", timestamp="time", freq="1D"
    )

    pd.testing.assert_index_equal(df.index, original_index)
    assert list(df.columns) == original_columns
    np.testing.assert_array_equal(df.values, original_values)


def test_from_long_dataframe_does_not_mutate_caller_when_index_not_datetime():
    """
    Regression test for GH-3263 — the second branch (no ``timestamp``
    argument, but existing index is not already a DatetimeIndex). The
    old code path did ``dataframe.index = pd.to_datetime(dataframe.index)``
    which mutated the caller's frame.
    """
    N, T = 2, 4
    # Use a string index so the constructor takes the
    # "not isinstance(index, DatetimeIndexOpsMixin)" branch.
    string_index = [
        ts.isoformat()
        for ts in pd.date_range("2021-01-01", periods=T, freq="1D")
    ]
    df = pd.DataFrame(
        {
            "target": np.arange(N * T, dtype=float),
            "item": T * ["A"] + T * ["B"],
        },
        index=2 * string_index,
    )
    original_index = df.index.copy()

    pandas.PandasDataset.from_long_dataframe(df, item_id="item", freq="1D")

    pd.testing.assert_index_equal(df.index, original_index)


@pytest.mark.parametrize(
    "freq, expected",
    [
        ("YS", "Y"),
        ("YS-JAN", "Y-DEC"),
        ("YS-APR", "Y-MAR"),
        ("YS-JUL", "Y-JUN"),
        ("2YS", "2Y"),
        ("BYS", "Y"),
        ("BYS-JUL", "Y-JUN"),
        ("MS", "M"),
        ("BMS", "M"),
        ("QS", "Q"),
        ("QS-JAN", "Q-DEC"),
        ("QS-APR", "Q-MAR"),
        ("QS-OCT", "Q-SEP"),
        ("QS-NOV", "Q-OCT"),
        ("BQS", "Q"),
        ("BQS-NOV", "Q-OCT"),
        ("YE", "Y"),
        ("YE-JAN", "Y-JAN"),
        ("ME", "M"),
        ("QE", "Q"),
        ("QE-MAR", "Q-MAR"),
        ("D", "D"),
        ("1D", "1D"),
        ("2h", "2h"),
    ],
)
def test_to_period_freq(freq, expected):
    result = pandas.to_period_freq(freq)
    assert result == expected
    pd.period_range("2020-01-01", periods=2, freq=result)


@pytest.mark.parametrize(
    "freq, expected_start, expected_end",
    [
        ("YS-JAN", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-12-31")),
        ("YS-APR", pd.Timestamp("2020-04-01"), pd.Timestamp("2021-03-31")),
        ("YS-JUL", pd.Timestamp("2020-07-01"), pd.Timestamp("2021-06-30")),
        ("QS-JAN", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-03-31")),
        ("QS-FEB", pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30")),
        ("QS-APR", pd.Timestamp("2020-01-01"), pd.Timestamp("2020-03-31")),
        ("QS-NOV", pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30")),
    ],
)
def test_to_period_freq_preserves_start_anchored_boundaries(
    freq, expected_start, expected_end
):
    period_freq = pandas.to_period_freq(freq)
    idx = pd.date_range("2020-01-01", periods=2, freq=freq)
    df = pd.DataFrame({"target": [1.0, 2.0]}, index=idx)
    entry = next(iter(pandas.PandasDataset(df, freq=freq)))
    period = pd.Period(idx[0], freq=period_freq)
    assert entry["start"] == period
    assert period.start_time == expected_start
    assert period.end_time.normalize() == expected_end


@pytest.mark.parametrize(
    "freq",
    [
        "YS",
        "MS",
        "QS",
        "YE",
        "ME",
        "QE",
        "BYS",
        "BMS",
        "BQS",
        "BYE",
        "BME",
        "BQE",
    ],
)
def test_pandas_dataset_with_explicit_period_frequencies(freq):
    idx = pd.date_range("2020-01-01", periods=3, freq=freq)
    df = pd.DataFrame({"target": [1.0, 2.0, 3.0]}, index=idx)
    ds_explicit = pandas.PandasDataset(df, freq=freq)
    entry_explicit = next(iter(ds_explicit))
    assert isinstance(entry_explicit["start"], pd.Period)
    assert len(entry_explicit["target"]) == 3


@pytest.mark.parametrize("freq", ["YS", "MS", "QS"])
def test_from_long_dataframe_with_period_frequencies(freq):
    timestamps = pd.date_range("2020-01-01", periods=3, freq=freq).to_list()
    df = pd.DataFrame(
        {
            "time": 2 * timestamps,
            "target": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "item": ["A", "A", "A", "B", "B", "B"],
        }
    )
    ds = pandas.PandasDataset.from_long_dataframe(
        df, target="target", timestamp="time", item_id="item", freq=freq
    )
    entries = list(ds)
    assert len(entries) == 2
    for entry in entries:
        assert isinstance(entry["start"], pd.Period)
        assert len(entry["target"]) == 3
