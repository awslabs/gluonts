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

from typing import List, Optional

import pytest
import torch

from gluonts.torch.model.deepar import DeepARLightningModule, DeepARModel


@pytest.mark.parametrize(
    "num_feat_dynamic_real, num_feat_static_real, num_feat_static_cat, cardinality, scaling",
    [
        (5, 4, 1, [1], True),
        (1, 4, 2, [2, 3], False),
        (5, 1, 3, [4, 5, 6], True),
        (5, 4, 1, [1], False),
    ],
)
def test_deepar_modules(
    num_feat_dynamic_real: int,
    num_feat_static_real: int,
    num_feat_static_cat: int,
    cardinality: Optional[List[int]],
    scaling: bool,
):
    batch_size = 4
    prediction_length = 6
    context_length = 12

    lightning_module = DeepARLightningModule(
        model_kwargs={
            "freq": "1h",
            "context_length": context_length,
            "prediction_length": prediction_length,
            "num_feat_dynamic_real": num_feat_dynamic_real,
            "num_feat_static_real": num_feat_static_real,
            "num_feat_static_cat": num_feat_static_cat,
            "cardinality": cardinality,
            "scaling": scaling,
        }
    )
    model = lightning_module.model

    # TODO uncomment the following
    # torch.jit.script(model)

    feat_static_cat = torch.zeros(
        batch_size, num_feat_static_cat, dtype=torch.long
    )
    feat_static_real = torch.ones(batch_size, num_feat_static_real)
    past_time_feat = torch.ones(
        batch_size, model._past_length, num_feat_dynamic_real
    )
    future_time_feat = torch.ones(
        batch_size, prediction_length, num_feat_dynamic_real
    )
    past_target = torch.ones(batch_size, model._past_length)
    past_observed_values = torch.ones(batch_size, model._past_length)
    future_target = torch.ones(batch_size, prediction_length)
    future_observed_values = torch.ones(batch_size, prediction_length)

    params, scale, _, _, _ = model.unroll_lagged_rnn(
        feat_static_cat,
        feat_static_real,
        past_time_feat,
        past_target,
        past_observed_values,
        future_time_feat,
        future_target,
    )

    assert scale.shape == (batch_size, 1)
    for p in params:
        assert p.shape == (batch_size, context_length + prediction_length - 1)

    distr = model.output_distribution(params, scale)

    assert distr.batch_shape == (
        batch_size,
        context_length + prediction_length - 1,
    )
    assert distr.event_shape == ()

    sliced_distr = model.output_distribution(params, scale, trailing_n=2)

    assert sliced_distr.batch_shape == (batch_size, 2)
    assert sliced_distr.event_shape == ()

    samples = model(
        feat_static_cat,
        feat_static_real,
        past_time_feat,
        past_target,
        past_observed_values,
        future_time_feat,
    )

    assert samples.shape == (batch_size, 100, prediction_length)

    log_densities = model.log_prob(
        feat_static_cat,
        feat_static_real,
        past_time_feat,
        past_target,
        past_observed_values,
        future_time_feat,
        future_target,
    )

    assert log_densities.shape == (batch_size,)

    log_densities = model.log_prob(
        feat_static_cat,
        feat_static_real,
        past_time_feat,
        past_target,
        past_observed_values,
        future_time_feat,
        samples.transpose(0, 1),  # TODO: ugly!
    )

    assert log_densities.shape == (100, batch_size)

    batch = dict(
        feat_static_cat=feat_static_cat,
        feat_static_real=feat_static_real,
        past_time_feat=past_time_feat,
        future_time_feat=future_time_feat,
        past_target=past_target,
        past_observed_values=past_observed_values,
        future_target=future_target,
        future_observed_values=future_observed_values,
    )

    assert lightning_module.training_step(batch, batch_idx=0).shape == ()
    assert lightning_module.validation_step(batch, batch_idx=0).shape == ()


@pytest.mark.parametrize(
    "prediction_length, context_length, lags_seq",
    [
        (1, 5, [1, 10, 15]),
        (1, 5, [3, 6, 9, 10]),
        (2, 5, [1, 2, 7]),
        (2, 5, [2, 3, 4, 6]),
        (4, 5, [1, 5, 9, 11]),
        (4, 5, [7, 8, 13, 14]),
    ],
)
def test_rnn_input(
    prediction_length: int, context_length: int, lags_seq: List[int]
):
    num_samples = 10
    history_length = max(lags_seq) + context_length - 1

    model = DeepARModel(
        freq="D",
        prediction_length=prediction_length,
        context_length=context_length,
        lags_seq=lags_seq,
        scaling=False,
        num_parallel_samples=num_samples,
    )

    # Construct test batch of size 1, such that:
    # - target values are increasing integers
    # - there is one dynamic feature that is equal to the target
    #
    # Since scaling=False, this way we can compare lagged target
    # values and dynamic feature and verify that the expected values
    # are given as input to the RNN, at the expected time index.

    batch = {
        "feat_static_cat": torch.tensor([[0]], dtype=torch.int64),
        "feat_static_real": torch.tensor([[0.0]], dtype=torch.float32),
        "past_time_feat": torch.arange(
            history_length, dtype=torch.float32
        ).view(1, history_length, 1),
        "past_target": torch.arange(history_length, dtype=torch.float32).view(
            1, history_length
        ),
        "past_observed_values": torch.arange(
            history_length, dtype=torch.float32
        ).view(1, history_length),
    }

    # test with no future_target (only one step prediction)

    batch["future_time_feat"] = torch.arange(
        history_length,
        history_length + 1,
        dtype=torch.float32,
    ).view(1, 1, 1)

    rnn_input, scale, _ = model.prepare_rnn_input(**batch)

    assert (scale == 1.0).all()

    ref = torch.arange(
        history_length - context_length + 1,
        history_length + 1,
        dtype=torch.float32,
    )

    for idx, lag in enumerate(lags_seq):
        assert torch.equal(ref - lag, rnn_input[0, :, idx])

    # test with all future data

    batch["future_time_feat"] = torch.arange(
        history_length,
        history_length + prediction_length,
        dtype=torch.float32,
    ).view(1, prediction_length, 1)

    batch["future_target"] = torch.arange(
        history_length,
        history_length + prediction_length,
        dtype=torch.float32,
    ).view(1, prediction_length)

    rnn_input, scale, _ = model.prepare_rnn_input(**batch)

    assert (scale == 1.0).all()

    ref = torch.arange(
        history_length - context_length + 1,
        history_length + prediction_length,
        dtype=torch.float32,
    )

    for idx, lag in enumerate(lags_seq):
        assert torch.equal(ref - lag, rnn_input[0, :, idx])


@pytest.mark.parametrize(
    "prediction_length, lags_seq, num_parallel_samples, scaling",
    [
        (1, [1], 10, True),
        (2, [1], 10, False),
        (7, [1, 2, 5], 16, True),
        (12, [1, 10, 3, 10], 8, True),
        (24, [1, 2, 7, 14, 28], 20, False),
    ],
)
def test_deepar_forward_ring_buffer_exact_equivalence(
    prediction_length: int,
    lags_seq: List[int],
    num_parallel_samples: int,
    scaling: bool,
):
    torch.manual_seed(123)
    batch_size = 3
    context_length = 8
    model = DeepARModel(
        freq="D",
        context_length=context_length,
        prediction_length=prediction_length,
        num_feat_dynamic_real=3,
        num_feat_static_real=2,
        num_feat_static_cat=2,
        cardinality=[4, 5],
        lags_seq=lags_seq,
        scaling=scaling,
        num_parallel_samples=num_parallel_samples,
    )
    model.eval()

    feat_static_cat = torch.randint(0, 4, (batch_size, 2))
    feat_static_real = torch.randn(batch_size, 2)
    past_time_feat = torch.randn(batch_size, model._past_length, 3)
    past_target = torch.rand(batch_size, model._past_length) * 50.0 + 1.0
    past_observed_values = torch.ones(batch_size, model._past_length)
    future_time_feat = torch.randn(batch_size, prediction_length, 3)

    with torch.no_grad():
        torch.manual_seed(999)
        actual = model(
            feat_static_cat,
            feat_static_real,
            past_time_feat,
            past_target,
            past_observed_values,
            future_time_feat,
        )

        # Reference unrolled decoding using full history concatenation
        torch.manual_seed(999)
        params, scale, _, static_feat, state = model.unroll_lagged_rnn(
            feat_static_cat,
            feat_static_real,
            past_time_feat,
            past_target,
            past_observed_values,
            future_time_feat[:, :1],
        )
        rep_scale = scale.repeat_interleave(num_parallel_samples, dim=0)
        rep_static = static_feat.repeat_interleave(
            num_parallel_samples, dim=0
        ).unsqueeze(1)
        rep_past = (
            past_target.repeat_interleave(num_parallel_samples, dim=0)
            / rep_scale
        )
        rep_time = future_time_feat.repeat_interleave(
            num_parallel_samples, dim=0
        )
        rep_state = [
            s.repeat_interleave(num_parallel_samples, dim=1) for s in state
        ]
        rep_params = [
            p.repeat_interleave(num_parallel_samples, dim=0) for p in params
        ]
        distr = model.output_distribution(
            rep_params, trailing_n=1, scale=rep_scale
        )
        sample = distr.sample()
        samples = [sample]
        for k in range(1, prediction_length):
            scaled = sample / rep_scale
            feats = torch.cat((rep_static, rep_time[:, k : k + 1]), dim=-1)
            full = torch.cat((rep_past, scaled), dim=1)
            lags = torch.stack(
                [
                    full[:, -lag - 1 : -lag if lag > 0 else None]
                    for lag in model.lags_seq
                ],
                dim=-1,
            )
            rnn_in = torch.cat((lags, feats), dim=-1)
            out, rep_state = model.rnn(rnn_in, rep_state)
            rep_past = torch.cat((rep_past, scaled), dim=1)
            p = model.param_proj(out)
            sample = model.output_distribution(p, scale=rep_scale).sample()
            samples.append(sample)
        expected = torch.cat(samples, dim=1).reshape(
            -1, num_parallel_samples, prediction_length
        )

    assert torch.equal(actual, expected)


def test_deepar_unroll_and_loss_backward_grad():
    torch.manual_seed(0)
    model = DeepARModel(
        freq="D",
        context_length=4,
        prediction_length=6,
        lags_seq=[1, 2, 4, 8],
        num_parallel_samples=3,
    )
    inputs = model.describe_inputs(batch_size=2).zeros()
    inputs["past_target"] = torch.randn_like(inputs["past_target"]) + 2.0
    inputs["future_target"] = torch.randn(2, 6) + 2.0
    inputs["future_observed_values"] = torch.ones(2, 6)
    inputs["past_target"].requires_grad_(True)
    loss = model.loss(**inputs).sum()
    grad = torch.autograd.grad(loss, inputs["past_target"])[0]
    assert grad.shape == inputs["past_target"].shape
    assert torch.isfinite(grad).all()
