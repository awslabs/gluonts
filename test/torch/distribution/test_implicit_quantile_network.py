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

from gluonts.torch.distributions import ImplicitQuantileNetworkOutput


@pytest.mark.parametrize("prediction_length", [1, 5])
def test_unit_output_domain(prediction_length: int):
    torch.manual_seed(0)
    distr_output = ImplicitQuantileNetworkOutput(output_domain="unit")
    args_proj = distr_output.get_args_proj(in_features=8).eval()

    inputs = torch.randn(32, prediction_length, 8)
    torch.manual_seed(1)
    outputs, taus = args_proj(inputs)
    assert outputs.shape == (32, prediction_length)
    assert ((outputs > 0) & (outputs < 1)).all()

    # the mapping applies to each time step on its own
    args_proj.output_domain_map = None
    torch.manual_seed(1)
    unbounded, _ = args_proj(inputs)
    torch.testing.assert_close(torch.logit(outputs), unbounded)
