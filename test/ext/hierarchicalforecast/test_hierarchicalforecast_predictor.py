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

from pathlib import Path
from tempfile import TemporaryDirectory
import itertools
import pytest

from statsforecast.core import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS
from hierarchicalforecast.core import HierarchicalReconciliation
from hierarchicalforecast.methods import (
    BottomUp,
    ERM,
    MiddleOut,
    MinTrace,
    OptimalCombination,
    TopDown,
)

from gluonts.evaluation import MultivariateEvaluator, backtest_metrics
from gluonts.model import Predictor
from gluonts.core import serde
from gluonts.ext.hierarchicalforecast import (
    ModelConfig,
    HierarchicalForecastPredictor,
)
from gluonts.time_feature import hour_of_day

TOLERANCE = 10.0
SEASON_LENGTH = 2
QUANTILE_LEVELS = [0.5, 0.1, 0.9, 0.95]
PREDICTION_LENGTH = 1
TS_NAMES = ["total", "A", "B", "A-1", "A-2", "B-1", "B-2"]
TAGS = {
    "L0": ["total"],
    "L0/L1": ["A", "B"],
    "L0/L1/L2": ["A-1", "A-2", "B-1", "B-2"],
}


def generate_test_inputs(season_length: int) -> list():
    base_models = [AutoARIMA, AutoETS]
    model_params = {"season_length": season_length}
    reconcilers = {
        "BottomUp": BottomUp,
        "TopDown": TopDown,
        "MiddleOut": MiddleOut,
        "MinTrace": MinTrace,
        "OptimalCombination": OptimalCombination,
        "ERM": ERM,
    }

    top_down_proportions = [
        "forecast_proportions",
        "average_proportions",
        "proportion_averages",
    ]
    mintrace_methods = ["ols", "wls_struct", "wls_var", "mint_shrink"]
    optimalcombination_methods = ["ols", "wls_struct"]
    erm_methods = ["closed", "reg", "reg_bu"]

    reconciler_params = {
        "BottomUp": [{}],
        "TopDown": [{"method": method} for method in top_down_proportions],
        "MiddleOut": [
            {"top_down_method": method, "middle_level": "L0/L1"}
            for method in top_down_proportions
        ],
        "MinTrace": [{"method": method} for method in mintrace_methods],
        "OptimalCombination": [
            {"method": method} for method in optimalcombination_methods
        ],
        "ERM": [{"method": method} for method in erm_methods],
    }

    test_input = []
    for base_model in base_models:
        for reconciler in reconcilers:
            test_input.extend(
                list(
                    itertools.product(
                        [base_model],
                        [reconcilers[reconciler]],
                        [model_params],
                        reconciler_params[reconciler],
                    )
                )
            )

    return test_input


test_input = generate_test_inputs(SEASON_LENGTH)


@pytest.mark.parametrize(
    "base_model, reconciler, model_params, reconciler_params",
    test_input,
)
def test_predictor_serialization(
    sine7, base_model, reconciler, model_params, reconciler_params
):
    train_datasets = sine7(nonnegative=True)

    (_train_dataset, _test_dataset, metadata) = (
        train_datasets.train,
        train_datasets.test,
        train_datasets.metadata,
    )

    S = metadata.S

    predictor = HierarchicalForecastPredictor(
        prediction_length=PREDICTION_LENGTH,
        base_model=base_model,
        reconciler=reconciler,
        S=S,
        tags=TAGS,
        ts_names=TS_NAMES,
        quantile_levels=QUANTILE_LEVELS,
        model_params=model_params,
        reconciler_params=reconciler_params,
    )
    assert predictor == serde.decode(serde.encode(predictor))

    with TemporaryDirectory() as temp_dir:
        predictor.serialize(Path(temp_dir))
        predictor_copy = Predictor.deserialize(Path(temp_dir))

    assert predictor_copy == predictor


@pytest.mark.parametrize(
    "base_model, reconciler, model_params, reconciler_params",
    test_input,
)
def test_predictor_working(
    sine7, base_model, reconciler, model_params, reconciler_params
):
    train_datasets = sine7(
        prediction_length=PREDICTION_LENGTH,
        nonnegative=True,
        seq_length=25,
        bias=1,
    )

    (_train_dataset, test_dataset, metadata) = (
        train_datasets.train,
        train_datasets.test,
        train_datasets.metadata,
    )

    S = metadata.S

    predictor = HierarchicalForecastPredictor(
        prediction_length=PREDICTION_LENGTH,
        base_model=base_model,
        reconciler=reconciler,
        S=S,
        tags=TAGS,
        ts_names=TS_NAMES,
        quantile_levels=QUANTILE_LEVELS,
        model_params=model_params,
        reconciler_params=reconciler_params,
    )

    agg_metrics, item_metrics = backtest_metrics(
        test_dataset=test_dataset,
        predictor=predictor,
        evaluator=MultivariateEvaluator(
            quantiles=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
        ),
    )

    assert agg_metrics["mean_wQuantileLoss"] < TOLERANCE
    assert agg_metrics["NRMSE"] < TOLERANCE
    assert agg_metrics["RMSE"] < TOLERANCE


@pytest.mark.parametrize(
    "quantile_levels, intervals, forecast_keys, statsforecast_keys",
    [
        (
            [0.5, 0.2, 0.6, 0.9, 0.8, 0.1],
            [0, 20, 60, 80],
            ["mean", "0.5", "0.2", "0.6", "0.9", "0.8", "0.1"],
            ["mean", "lo-0", "lo-60", "hi-20", "hi-80", "hi-60", "lo-80"],
        ),
    ],
)
def test_model_config(
    quantile_levels, intervals, forecast_keys, statsforecast_keys
):
    config = ModelConfig(quantile_levels=quantile_levels)
    assert config.intervals == intervals
    assert config.forecast_keys == forecast_keys
    assert config.statsforecast_keys == statsforecast_keys


# `base_model` and `reconciler` are decoded as type references and called with
# `model_params` / `reconciler_params` in `__init__`.

S_MATRIX = [
    [1, 1, 1, 1],
    [1, 1, 0, 0],
    [0, 0, 1, 1],
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
]


def make_predictor(**kwargs):
    params = dict(
        prediction_length=PREDICTION_LENGTH,
        base_model=AutoARIMA,
        reconciler=BottomUp,
        S=S_MATRIX,
        tags=TAGS,
        ts_names=TS_NAMES,
        model_params={"season_length": SEASON_LENGTH},
    )
    params.update(kwargs)
    return HierarchicalForecastPredictor(**params)


def type_ref(class_name):
    return {"__kind__": "type", "class": class_name}


def test_predictor_decode_roundtrip():
    predictor = make_predictor(
        reconciler=TopDown, reconciler_params={"method": "average_proportions"}
    )
    assert serde.decode(serde.encode(predictor)) == predictor


@pytest.mark.parametrize(
    "value", [AutoARIMA, AutoETS, BottomUp, MinTrace, TopDown]
)
def test_type_refs_are_decoded(value):
    assert serde.decode(serde.encode(value)) is value


@pytest.mark.parametrize(
    "class_name",
    [
        # defined in the packages, but not a model / reconciler
        "statsforecast.core.StatsForecast",
        "statsforecast.models.auto_arima_f",
        "hierarchicalforecast.core.HierarchicalReconciliation",
        # re-exported by the packages
        "statsforecast.core.Path",
        "statsforecast.core.ProcessPoolExecutor",
        "statsforecast.models.minimize",
        "statsforecast.models.np.ndarray",
        "hierarchicalforecast.methods.deepcopy",
        "hierarchicalforecast.methods.OrderedDict",
        "hierarchicalforecast.methods.ThreadPoolExecutor",
    ],
)
def test_type_refs_reject_other_names(class_name):
    with pytest.raises(ValueError, match="is not a serde-decodable type ref"):
        serde.decode(type_ref(class_name))


@pytest.mark.parametrize(
    "class_name",
    [
        "statsforecast.models.AutoARIMA",
        "hierarchicalforecast.methods.BottomUp",
    ],
)
@pytest.mark.parametrize("kind", ["instance", "stateful"])
def test_models_are_not_instantiated_during_decoding(class_name, kind):
    # only allowed as type references
    with pytest.raises(ValueError, match="is not a serde-decodable name"):
        serde.decode({"__kind__": kind, "class": class_name, "kwargs": {}})


@pytest.mark.parametrize(
    "base_model",
    [dict, BottomUp, StatsForecast, AutoARIMA(), hour_of_day, None],
)
def test_predictor_rejects_base_model(base_model):
    with pytest.raises(ValueError, match="`base_model` must be"):
        make_predictor(base_model=base_model)


@pytest.mark.parametrize(
    "reconciler",
    [dict, AutoARIMA, HierarchicalReconciliation, BottomUp(), hour_of_day],
)
def test_predictor_rejects_reconciler(reconciler):
    with pytest.raises(ValueError, match="`reconciler` must be"):
        make_predictor(reconciler=reconciler)


@pytest.mark.parametrize("params", ["model_params", "reconciler_params"])
@pytest.mark.parametrize(
    "value",
    [
        object(),
        hour_of_day,
        AutoARIMA,
        [1, object()],
        {1: 2},
        {"a": {"b": hour_of_day}},
    ],
)
def test_predictor_rejects_non_primitive_params(params, value):
    with pytest.raises(ValueError, match="may only contain"):
        make_predictor(**{params: {"x": value}})


@pytest.mark.parametrize(
    "key, value, match",
    [
        (
            "base_model",
            type_ref("statsforecast.core.StatsForecast"),
            "is not a serde-decodable type ref",
        ),
        (
            "base_model",
            type_ref("gluonts.model.seasonal_naive.SeasonalNaivePredictor"),
            "`base_model` must be",
        ),
        (
            "reconciler",
            type_ref("statsforecast.models.AutoARIMA"),
            "`reconciler` must be",
        ),
        (
            "model_params",
            {"season_length": type_ref("gluonts.time_feature.hour_of_day")},
            "may only contain",
        ),
        (
            "reconciler_params",
            {"method": type_ref("statsforecast.models.AutoARIMA")},
            "may only contain",
        ),
    ],
)
def test_predictor_guard_on_decode(tmp_path, key, value, match):
    encoded = serde.encode(make_predictor())
    encoded["kwargs"][key] = value
    with pytest.raises(ValueError, match=match):
        serde.decode(encoded)

    make_predictor().serialize(tmp_path)
    (tmp_path / "predictor.json").write_text(serde.dump_json(encoded))
    with pytest.raises(ValueError, match=match):
        Predictor.deserialize(tmp_path)
