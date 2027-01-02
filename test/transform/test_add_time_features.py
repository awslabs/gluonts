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

from typing import Dict, List

import pandas as pd
import numpy as np
import pytest

from gluonts.core.component import equals
from gluonts.core.serde import dump_json, load_json
from gluonts.dataset.common import Dataset, ListDataset
from gluonts.dataset.util import to_pandas
from gluonts.transform.feature import AddTimeFeatures
from gluonts.time_feature import (
    Constant,
    TimeFeature,
    day_of_month,
    day_of_week,
    day_of_year,
    hour_of_day,
    minute_of_hour,
    month_of_year,
    second_of_minute,
    time_features_from_frequency_str,
    week_of_year,
)


def compute_time_features(
    entry: Dict,
    time_features: List[TimeFeature],
    pred_length: int = 0,
    dtype=np.float32,
):
    assert pred_length >= 0
    index = to_pandas(entry, freq=entry["start"].freq).index

    if pred_length > 0:
        index = index.union(
            pd.period_range(
                index[-1] + 1, index[-1] + pred_length, freq=index.freq
            )
        )

    feature_arrays = [feat(index) for feat in time_features]
    return np.vstack(feature_arrays).astype(dtype)


@pytest.mark.parametrize(
    "dataset, time_features",
    [
        (
            ListDataset(
                data_iter=[
                    {"start": "2021-01-01 00:00:06", "target": [1.0] * 50},
                    {"start": "2021-01-12 00:45:17", "target": [1.0] * 50},
                    {"start": "2021-02-18 12:00:28", "target": [1.0] * 50},
                    {"start": "2021-05-27 07:10:39", "target": [1.0] * 50},
                ],
                freq=freq_str,
            ),
            time_features_from_frequency_str(freq_str) + [month_of_year],
        )
        for freq_str in [
            "2M",
            "3W",
            "3W-MON",
            "3W-TUE",
            "3W-WED",
            "3W-THU",
            "3W-FRI",
            "3W-SAT",
            "2D",
            "5h",
        ]
    ],
)
@pytest.mark.parametrize("pred_length", [0, 1, 2, 10])
def test_AddTimeFeatures_correctness(
    dataset: Dataset, time_features: List[TimeFeature], pred_length: int
):
    transform = AddTimeFeatures(
        start_field="start",
        target_field="target",
        output_field="features",
        time_features=time_features,
        pred_length=pred_length,
    )
    for entry, transformed_entry in zip(
        dataset, transform(dataset, is_train=(pred_length == 0))
    ):
        expected_features = compute_time_features(
            entry, time_features, pred_length
        )
        assert np.allclose(expected_features, transformed_entry["features"])


@pytest.mark.parametrize(
    "start_str, freq_str, length",
    [
        ("2020-01-01 00:00:00", "h", 72),
        ("2019-12-31 18:30:00", "h", 100),
        ("2019-12-31 23:00:00", "5h", 40),
        ("1969-12-31 22:00:00", "h", 60),
        ("1900-02-28 00:00:00", "D", 800),
        ("2000-02-28 00:00:00", "D", 800),
        ("2020-02-28 00:00:00", "D", 800),
        ("2100-02-28 00:00:00", "D", 800),
        ("2021-05-27 07:10:39", "min", 300),
        ("2021-05-27 07:10:39", "7min", 300),
        ("2021-05-27 07:10:39", "s", 300),
        ("2021-05-27 07:10:39", "11s", 300),
        ("2021-05-27 07:10:39", "ms", 100),
        ("2021-05-27 07:10:39", "us", 100),
        ("2021-05-27 07:10:39", "ns", 100),
        ("2020-01-01", "2W-TUE", 20),
        ("2020-01-01", "2M", 24),
        ("2020-01-01", "2Q-JAN", 16),
        ("2020-01-01", "2Y-JAN", 10),
    ],
)
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_add_time_features_exact_equivalence(
    start_str, freq_str, length, dtype
):
    all_std_features = [
        second_of_minute,
        minute_of_hour,
        hour_of_day,
        day_of_week,
        day_of_month,
        day_of_year,
        month_of_year,
        week_of_year,
    ]
    start = pd.Period(start_str, freq=freq_str)
    transform = AddTimeFeatures(
        start_field="start",
        target_field="target",
        output_field="features",
        time_features=all_std_features,
        pred_length=0,
        dtype=dtype,
    )
    entry = {"start": start, "target": np.ones(length, dtype=np.float32)}
    expected = compute_time_features(
        entry, all_std_features, pred_length=0, dtype=dtype
    )
    actual = transform.map_transform(entry.copy(), is_train=True)["features"]
    assert actual.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "freq_str, features",
    [
        (
            "h",
            [
                hour_of_day,
                day_of_week,
                minute_of_hour,
                day_of_month,
                second_of_minute,
                week_of_year,
            ],
        ),
        ("h", [minute_of_hour, second_of_minute]),
        ("h", [hour_of_day]),
        ("D", [day_of_week]),
        ("D", [hour_of_day, minute_of_hour]),
        ("h", [Constant(value=2.0), hour_of_day]),
        ("B", [day_of_week, day_of_month, day_of_year]),
    ],
)
@pytest.mark.parametrize("length", [0, 1, 5, 24, 25, 49, 100])
def test_add_time_features_edge_cases_and_fallbacks(
    freq_str, features, length
):
    start = pd.Period("2020-02-28 17:00:00", freq=freq_str)
    transform = AddTimeFeatures(
        start_field="start",
        target_field="target",
        output_field="features",
        time_features=features,
        pred_length=0,
        dtype=np.float32,
    )
    entry = {"start": start, "target": np.ones(length, dtype=np.float32)}
    expected = compute_time_features(
        entry, features, pred_length=0, dtype=np.float32
    )
    actual = transform.map_transform(entry.copy(), is_train=True)["features"]
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    np.testing.assert_array_equal(actual, expected)


def test_add_time_features_serde_roundtrip():
    transform = AddTimeFeatures(
        start_field="start",
        target_field="target",
        output_field="features",
        time_features=[hour_of_day, day_of_week, day_of_month, day_of_year],
        pred_length=12,
        dtype=np.float32,
    )
    restored = load_json(dump_json(transform))
    assert equals(restored, transform)
    entry = {
        "start": pd.Period("2021-06-15 08:00", freq="h"),
        "target": np.ones(100, dtype=np.float32),
    }
    np.testing.assert_array_equal(
        transform.map_transform(entry.copy(), is_train=False)["features"],
        restored.map_transform(entry.copy(), is_train=False)["features"],
    )
