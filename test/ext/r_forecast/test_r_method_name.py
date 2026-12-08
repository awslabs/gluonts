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

# `method_name` is checked before R is initialized, so these tests do not
# need R or rpy2.

import pytest

from gluonts.core import fqname_for, serde
from gluonts.ext.r_forecast import (
    RForecastPredictor,
    RHierarchicalForecastPredictor,
)

UNIVARIATE_KWARGS = dict(freq="D", prediction_length=3)
HIERARCHICAL_KWARGS = dict(
    freq="D",
    prediction_length=3,
    is_hts=True,
    target_dim=3,
    num_bottom_ts=2,
    nodes=[2],
    fmethod="ets",
)


@pytest.mark.parametrize(
    "cls, kwargs",
    [
        (RForecastPredictor, UNIVARIATE_KWARGS),
        (RHierarchicalForecastPredictor, HIERARCHICAL_KWARGS),
    ],
)
@pytest.mark.parametrize("method_name", ["system", "source", "ets.x", ""])
def test_rejects_unsupported_method_name(cls, kwargs, method_name):
    with pytest.raises(ValueError, match="is not supported"):
        cls(method_name=method_name, **kwargs)

    with pytest.raises(ValueError, match="is not supported"):
        serde.decode(
            {
                "__kind__": "instance",
                "class": fqname_for(cls),
                "kwargs": dict(kwargs, method_name=method_name),
            }
        )
