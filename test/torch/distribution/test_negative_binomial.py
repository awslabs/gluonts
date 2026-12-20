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

import numpy as np
import torch

from gluonts.torch.distributions.negative_binomial import (
    NegativeBinomial,
    NegativeBinomialOutput,
)


@pytest.mark.parametrize("probs", [0.05, 0.5, 0.8])
@pytest.mark.parametrize("total_count", [3, 7, 100])
def test_custom_neg_bin_logpdf_matches_scipy_neg_bin_logpdf(
    total_count, probs
):
    torch_dist = NegativeBinomial(total_count=total_count, probs=probs)
    scipy_dist = torch_dist.scipy_nbinom
    x = torch.randint(1, 20, (1000,))
    log_pdf_torch = torch_dist.log_prob(x).numpy()
    log_pdf_scipy = scipy_dist.logpmf(x.numpy())

    assert np.allclose(log_pdf_torch, log_pdf_scipy, rtol=1e-4)


@pytest.mark.parametrize("probs", [0.1, 0.5, 0.8])
@pytest.mark.parametrize("total_count", [3, 7, 100])
@pytest.mark.parametrize("value", [11.0, 5.0, 9.0])
def test_custom_neg_bin_cdf(total_count, probs, value):
    torch_dist = NegativeBinomial(total_count=total_count, probs=probs)
    scipy_dist = torch_dist.scipy_nbinom

    torch_cdf = torch_dist.cdf(torch.as_tensor(value)).numpy()
    scipy_cdf = scipy_dist.cdf(np.asarray(value))

    assert np.allclose(torch_cdf, scipy_cdf)


@pytest.mark.parametrize("probs", [0.1, 0.5, 0.8])
@pytest.mark.parametrize("total_count", [3, 7, 100])
@pytest.mark.parametrize("value", [0.1, 0.5, 0.9])
def test_custom_neg_bin_icdf(total_count, probs, value):
    torch_dist = NegativeBinomial(total_count=total_count, probs=probs)
    scipy_dist = torch_dist.scipy_nbinom

    torch_icdf = torch_dist.icdf(
        torch.as_tensor(value, dtype=torch.float64)
    ).numpy()
    scipy_icdf = scipy_dist.ppf(np.asarray(value))

    assert np.allclose(torch_icdf, scipy_icdf)


def test_large_logits_geometric_quantile():
    # With one success, the quantile has a closed form.
    logits = torch.tensor([20.0, 26.724], dtype=torch.float32)
    dist = NegativeBinomial(total_count=1, logits=logits)
    assert torch.all(dist.probs == 1)
    u = torch.tensor([0.5, 0.328], dtype=torch.float64)
    expected = (
        torch.ceil(-torch.log1p(-u) / torch.log1p(torch.exp(-logits.double())))
        - 1
    )
    actual = dist.icdf(u)
    torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1)
    torch.testing.assert_close(dist.cdf(actual), u, rtol=1e-7, atol=1e-8)


def test_negative_binomial_probability_endpoints():
    probs = torch.tensor([0.0, 0.25, 0.75])
    dist = NegativeBinomial(total_count=2, probs=probs)
    # Accessing logits clamps zero probabilities. The original distribution
    # must still put all its mass at zero for the first batch member.
    _ = dist.logits
    actual = dist.cdf(torch.zeros(3, dtype=torch.float64))
    torch.testing.assert_close(actual, (1 - probs.double()).square())
    assert actual[0] == 1


def test_negative_binomial_scaling_preserves_logits_and_gradients():
    output = NegativeBinomialOutput()
    logits = torch.tensor([[0.2, -0.7], [0.4, 1.0]], requires_grad=True)
    count = torch.tensor([[1.0], [2.0]])
    args = (count, logits)
    mean = count * logits.detach().exp()
    scale = torch.tensor([[0.5], [3.0]])

    scaled = output.distribution(args, scale=scale)
    unscaled = output.distribution(args)
    torch.testing.assert_close(scaled.mean, mean * scale)
    torch.testing.assert_close(unscaled.mean, mean)
    (scaled.mean + unscaled.mean).sum().backward()
    torch.testing.assert_close(logits.grad, mean * (1 + scale))
