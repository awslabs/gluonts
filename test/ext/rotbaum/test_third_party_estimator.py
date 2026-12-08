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

import pytest

from gluonts.core import fqname_for, serde
from gluonts.dataset.jsonl import JsonLinesFile
from gluonts.ext.rotbaum import TreeEstimator, TreePredictor
from gluonts.ext.rotbaum._estimator import ThirdPartyEstimator
from gluonts.model.predictor import (
    Localizer,
    ParallelizedPredictor,
    Predictor,
    RepresentablePredictor,
)


def _type_ref(cls):
    return {"__kind__": "type", "class": fqname_for(cls)}


def test_decode_rejects_non_predictor_cls():
    # `JsonLinesFile` cannot be decoded directly, nor through the wrapper
    path = {"__kind__": "instance", "class": "pathlib.Path", "args": ["x"]}
    direct = {
        "__kind__": "instance",
        "class": fqname_for(JsonLinesFile),
        "kwargs": {"path": path},
    }
    with pytest.raises(ValueError, match="is not a serde-decodable type"):
        serde.decode(direct)

    wrapped = {
        "__kind__": "instance",
        "class": fqname_for(ThirdPartyEstimator),
        "kwargs": {"predictor_cls": _type_ref(JsonLinesFile), "path": path},
    }
    with pytest.raises(ValueError, match="`predictor_cls` must be"):
        serde.decode(wrapped)


@pytest.mark.parametrize(
    "predictor_cls",
    [
        JsonLinesFile,
        Predictor,
        RepresentablePredictor,
        Localizer,
        ParallelizedPredictor,
    ],
)
def test_rejects_predictor_cls(predictor_cls):
    with pytest.raises(ValueError, match="`predictor_cls` must be"):
        ThirdPartyEstimator(predictor_cls=predictor_cls, prediction_length=3)


def test_tree_estimator_round_trip():
    estimator = TreeEstimator(freq="D", prediction_length=3)
    decoded = serde.decode(serde.encode(estimator))
    assert isinstance(decoded, TreeEstimator)
    assert isinstance(decoded.predictor, TreePredictor)

    wrapped = serde.decode(
        {
            "__kind__": "instance",
            "class": fqname_for(ThirdPartyEstimator),
            "kwargs": {
                "predictor_cls": _type_ref(TreePredictor),
                "freq": "D",
                "prediction_length": 3,
            },
        }
    )
    assert isinstance(wrapped.predictor, TreePredictor)
