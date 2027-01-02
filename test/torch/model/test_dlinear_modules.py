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
import torch

from gluonts.torch.model.d_linear.module import (
    DLinearModel,
    MovingAvg,
    SeriesDecomp,
)


@pytest.mark.parametrize("kernel_size", [1, 2, 3, 4, 12, 24, 25])
@pytest.mark.parametrize("context_length", [1, 4, 32])
def test_moving_avg_and_decomp_preserve_length(kernel_size, context_length):
    x = torch.arange(1, 2 * 3 * context_length + 1, dtype=torch.float32).view(
        2, context_length, 3
    )
    ma = MovingAvg(kernel_size=kernel_size, stride=1)
    out = ma(x)
    assert out.shape == x.shape
    assert torch.isfinite(out).all()

    decomp = SeriesDecomp(kernel_size=kernel_size)
    res, trend = decomp(x)
    assert res.shape == x.shape
    assert trend.shape == x.shape
    assert torch.allclose(res + trend, x, atol=1e-6)

    if kernel_size == 1:
        assert torch.equal(trend, x)
        assert torch.equal(res, torch.zeros_like(x))


@pytest.mark.parametrize("kernel_size", [1, 2, 4, 24, 25])
def test_dlinear_model_even_and_odd_kernel_size(kernel_size):
    model = DLinearModel(
        prediction_length=6,
        context_length=32,
        hidden_dimension=8,
        kernel_size=kernel_size,
    )
    inputs = model.describe_inputs(batch_size=3).zeros()
    inputs["past_target"] = torch.randn(3, 32) + 5.0
    inputs["past_observed_values"] = torch.ones(3, 32)
    future_target = torch.randn(3, 6) + 5.0
    future_observed = torch.ones(3, 6)

    distr_args, loc, scale = model(
        past_target=inputs["past_target"],
        past_observed_values=inputs["past_observed_values"],
    )
    assert distr_args[0].shape == (3, 6)
    assert loc.shape == (3, 1)
    assert scale.shape == (3, 1)

    loss = model.loss(
        past_target=inputs["past_target"],
        past_observed_values=inputs["past_observed_values"],
        future_target=future_target,
        future_observed_values=future_observed,
    )
    assert loss.shape == (3,)
    assert torch.isfinite(loss).all()
