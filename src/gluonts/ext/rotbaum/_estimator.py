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

from typing import Any

from gluonts.core import fqname_for
from gluonts.core.component import validated
from gluonts.core.serde._base import _is_decode_safe
from gluonts.dataset.common import Dataset
from gluonts.model.estimator import Estimator, Predictor

from ._predictor import TreePredictor


def _is_decodable_predictor(cls: Any) -> bool:
    return (
        isinstance(cls, type)
        and issubclass(cls, Predictor)
        and _is_decode_safe(cls, fqname_for(cls))
    )


class ThirdPartyEstimator(Estimator):
    """
    An `Estimator` that uses an external fitting mechanism, thus eliminating
    the need for a Trainer. Differs from DummyEstimator in that DummyEstimator
    does not use the training data, but merely trains at prediction time.

    Parameters
    ----------
    predictor_cls
        `Predictor` class to instantiate. Must be a class that `serde.decode`
        can instantiate, e.g. a `@validated` predictor from GluonTS or from a
        namespace registered with `serde.allow_decode_namespace`.
    **kwargs
        Keyword arguments to pass to the predictor constructor.
    """

    @validated()
    def __init__(self, predictor_cls: type, **kwargs) -> None:
        # `predictor_cls` is called with arbitrary kwargs, so only allow the
        # predictors that `serde.decode` would instantiate itself
        if not _is_decodable_predictor(predictor_cls):
            raise ValueError(
                "`predictor_cls` must be a serde-decodable Predictor class."
            )
        self.predictor = predictor_cls(**kwargs)

    def train(
        self, training_data: Dataset, validation_dataset=None
    ) -> Predictor:
        return self.predictor.train(training_data)


class TreeEstimator(ThirdPartyEstimator):
    @validated(
        getattr(TreePredictor.__init__, "Model")
    )  # Reuse the model Predictor model
    def __init__(self, **kwargs) -> None:
        super().__init__(predictor_cls=TreePredictor, **kwargs)
