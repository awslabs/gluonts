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

from gluonts.torch.distributions import StudentTOutput
from gluonts.torch.model.tide import TiDEEstimator, TiDEModel


@pytest.mark.parametrize(
    "num_layers_encoder, num_layers_decoder",
    [
        (1, 1),
        (1, 3),
        (3, 1),
        (4, 2),
        (2, 5),
    ],
)
def test_tide_model_respects_num_layers_decoder(
    num_layers_encoder: int, num_layers_decoder: int
):
    model = TiDEModel(
        context_length=8,
        prediction_length=4,
        num_feat_dynamic_real=3,
        num_feat_dynamic_proj=2,
        num_feat_static_real=1,
        num_feat_static_cat=1,
        cardinality=[2],
        embedding_dimension=[4],
        feat_proj_hidden_dim=4,
        encoder_hidden_dim=8,
        decoder_hidden_dim=8,
        temporal_hidden_dim=4,
        distr_hidden_dim=4,
        decoder_output_dim=4,
        dropout_rate=0.1,
        num_layers_encoder=num_layers_encoder,
        num_layers_decoder=num_layers_decoder,
        layer_norm=True,
        distr_output=StudentTOutput(),
        scaling="mean",
    )
    assert len(model.dense_encoder.encoder) == num_layers_encoder
    assert len(model.dense_decoder.decoder) == num_layers_decoder

    inputs = model.describe_inputs(batch_size=2).zeros()
    distr_args, loc, scale = model(**inputs)
    assert len(distr_args) == 3
    assert distr_args[0].shape == (2, 4)
    assert loc.shape == (2, 1)
    assert scale.shape == (2, 1)


def test_tide_estimator_respects_zero_dropout_and_decoder_layers():
    est_zero = TiDEEstimator(
        freq="D",
        prediction_length=4,
        num_layers_encoder=3,
        num_layers_decoder=2,
        dropout_rate=0.0,
    )
    assert est_zero.dropout_rate == 0.0
    module_zero = est_zero.create_lightning_module()
    assert module_zero.model.dropout_rate == 0.0
    assert len(module_zero.model.dense_encoder.encoder) == 3
    assert len(module_zero.model.dense_decoder.decoder) == 2
    for block in module_zero.model.dense_decoder.decoder:
        dropout_layers = [
            m for m in block.modules() if isinstance(m, torch.nn.Dropout)
        ]
        assert all(m.p == 0.0 for m in dropout_layers)

    est_default = TiDEEstimator(freq="D", prediction_length=4)
    assert est_default.dropout_rate == 0.3
    assert est_default.num_layers_encoder == 1
    assert est_default.num_layers_decoder == 1
