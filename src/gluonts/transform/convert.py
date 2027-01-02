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

from typing import Callable, Iterator, List, Optional, Tuple, Type

import numpy as np
from toolz import valmap

from gluonts.core.component import validated, tensor_to_numpy
from gluonts.dataset.common import DataEntry
from gluonts.exceptions import assert_data_error

from ._base import (
    FlatMapTransformation,
    MapTransformation,
    SimpleTransformation,
)


_ERF_COEFFS = (
    0.17087277,
    -0.82215223,
    1.48851587,
    -1.13520398,
    0.27886807,
    -0.18628806,
    0.09678418,
    0.37409196,
    1.00002368,
)

_ERFINV_COEFFS_LESSER = (
    2.81022636e-08,
    3.43273939e-07,
    -3.5233877e-06,
    -4.39150654e-06,
    0.00021858087,
    -0.00125372503,
    -0.00417768164,
    0.246640727,
    1.50140941,
)

_ERFINV_COEFFS_GE = (
    -0.000200214257,
    0.000100950558,
    0.00134934322,
    -0.00367342844,
    0.00573950773,
    -0.0076224613,
    0.00943887047,
    1.00167406,
    2.83297682,
)

_SQRT_2 = float(np.sqrt(2.0))


def erf(x: np.ndarray) -> np.ndarray:
    # Using numerical recipes approximation for erf function
    # accurate to 1E-7
    x_arr = np.asarray(x)
    if not np.issubdtype(x_arr.dtype, np.floating):
        x_arr = x_arr.astype(np.float64)

    t = np.abs(x_arr)
    t *= 0.5
    t += 1.0
    np.reciprocal(t, out=t)

    inner = np.zeros_like(x_arr)
    for c in _ERF_COEFFS:
        inner += c
        inner *= t

    inner -= 1.26551223
    inner -= np.square(x_arr)
    np.exp(inner, out=inner)
    inner *= t
    np.subtract(1.0, inner, out=inner)
    return np.copysign(inner, x_arr + 0.0)


def erfinv(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x)
    if not np.issubdtype(x_arr.dtype, np.floating):
        x_arr = x_arr.astype(np.float64)

    w = (1.0 - x_arr) * (1.0 + x_arr)
    np.log(w, out=w)
    np.negative(w, out=w)
    mask_lesser = w < 5.0

    out = np.empty_like(x_arr)

    if np.any(mask_lesser):
        x_l = x_arr[mask_lesser]
        p_l = np.full_like(x_l, _ERFINV_COEFFS_LESSER[0])
        w_l = w[mask_lesser]
        w_l -= 2.5
        for c in _ERFINV_COEFFS_LESSER[1:]:
            p_l *= w_l
            p_l += c
        out[mask_lesser] = p_l * x_l

    mask_ge = ~mask_lesser
    if np.any(mask_ge):
        x_ge = x_arr[mask_ge]
        p_ge = np.full_like(x_ge, _ERFINV_COEFFS_GE[0])
        w_ge = w[mask_ge]
        np.sqrt(w_ge, out=w_ge)
        w_ge -= 3.0
        for c in _ERFINV_COEFFS_GE[1:]:
            p_ge *= w_ge
            p_ge += c
        out[mask_ge] = p_ge * x_ge

    return out


class Valmap(SimpleTransformation):
    @validated()
    def __init__(self, fn: Callable) -> None:
        self.fn = fn

    def transform(self, data: DataEntry) -> DataEntry:
        return valmap(self.fn, data)


class AsNumpyArray(SimpleTransformation):
    """
    Converts the value of a field into a numpy array.

    Parameters
    ----------
    expected_ndim
        Expected number of dimensions. Throws an exception if the number of
        dimensions does not match.
    dtype
        numpy dtype to use.
    """

    @validated()
    def __init__(
        self, field: str, expected_ndim: int, dtype: Type = np.float32
    ) -> None:
        self.field = field
        self.expected_ndim = expected_ndim
        self.dtype = dtype

    def transform(self, data: DataEntry) -> DataEntry:
        value = np.asarray(data[self.field], dtype=self.dtype)

        assert_data_error(
            value.ndim == self.expected_ndim,
            'Input for field "{self.field}" does not have the required'
            "dimension (field: {self.field}, ndim observed: {value.ndim}, "
            "expected ndim: {self.expected_ndim})",
            value=value,
            self=self,
        )
        data[self.field] = value
        return data


class ExpandDimArray(SimpleTransformation):
    """
    Expand dims in the axis specified, if the axis is not present does nothing.
    (This essentially calls np.expand_dims)

    Parameters
    ----------
    field
        Field in dictionary to use
    axis
        Axis to expand (see np.expand_dims for details)
    """

    @validated()
    def __init__(self, field: str, axis: Optional[int] = None) -> None:
        self.field = field
        self.axis = axis

    def transform(self, data: DataEntry) -> DataEntry:
        if self.axis is not None:
            data[self.field] = np.expand_dims(data[self.field], axis=self.axis)
        return data


class VstackFeatures(SimpleTransformation):
    """
    Stack fields together using ``np.vstack`` when h_stack = False.
    Otherwise stack fields together using ``np.hstack``.

    Fields with value ``None`` are ignored.

    Parameters
    ----------
    output_field
        Field name to use for the output
    input_fields
        Fields to stack together
    drop_inputs
        If set to true the input fields will be dropped.
    h_stack
        To stack horizontally instead of vertically
    """

    @validated()
    def __init__(
        self,
        output_field: str,
        input_fields: List[str],
        drop_inputs: bool = True,
        h_stack: bool = False,
    ) -> None:
        self.output_field = output_field
        self.input_fields = input_fields
        self.cols_to_drop = (
            []
            if not drop_inputs
            else [
                fname for fname in self.input_fields if fname != output_field
            ]
        )
        self.h_stack = h_stack

    def transform(self, data: DataEntry) -> DataEntry:
        r = [
            data[fname]
            for fname in self.input_fields
            if data[fname] is not None
        ]
        output = np.vstack(r) if not self.h_stack else np.hstack(r)
        data[self.output_field] = output
        for fname in self.cols_to_drop:
            del data[fname]
        return data


class ConcatFeatures(SimpleTransformation):
    """
    Concatenate fields together using ``np.concatenate``.

    Fields with value ``None`` are ignored.

    Parameters
    ----------
    output_field
        Field name to use for the output
    input_fields
        Fields to stack together
    drop_inputs
        If set to true the input fields will be dropped.
    """

    @validated()
    def __init__(
        self,
        output_field: str,
        input_fields: List[str],
        drop_inputs: bool = True,
    ) -> None:
        self.output_field = output_field
        self.input_fields = input_fields
        self.cols_to_drop = (
            []
            if not drop_inputs
            else [
                fname for fname in self.input_fields if fname != output_field
            ]
        )

    def transform(self, data: DataEntry) -> DataEntry:
        r = [
            data[fname]
            for fname in self.input_fields
            if data[fname] is not None
        ]
        output = np.concatenate(r)
        data[self.output_field] = output
        for fname in self.cols_to_drop:
            del data[fname]
        return data


class SwapAxes(SimpleTransformation):
    """
    Apply `np.swapaxes` to fields.

    Parameters
    ----------
    input_fields
        Field to apply to
    axes
        Axes to use
    """

    @validated()
    def __init__(self, input_fields: List[str], axes: Tuple[int, int]) -> None:
        self.input_fields = input_fields
        self.axis1, self.axis2 = axes

    def transform(self, data: DataEntry) -> DataEntry:
        for field in self.input_fields:
            data[field] = self.swap(data[field])
        return data

    def swap(self, v):
        if isinstance(v, np.ndarray):
            return np.swapaxes(v, self.axis1, self.axis2)
        if isinstance(v, list):
            return [self.swap(x) for x in v]
        else:
            raise ValueError(
                f"Unexpected field type {type(v).__name__}, expected "
                "np.ndarray or list[np.ndarray]"
            )


class ListFeatures(SimpleTransformation):
    """
    Creates a new field which contains a list of features.

    Parameters
    ----------
    output_field
        Field name for output
    input_fields
        Fields to combine into list
    drop_inputs
        If true the input fields will be removed from the result.
    """

    @validated()
    def __init__(
        self,
        output_field: str,
        input_fields: List[str],
        drop_inputs: bool = True,
    ) -> None:
        self.output_field = output_field
        self.input_fields = input_fields
        self.cols_to_drop = (
            []
            if not drop_inputs
            else [
                fname for fname in self.input_fields if fname != output_field
            ]
        )

    def transform(self, data: DataEntry) -> DataEntry:
        data[self.output_field] = [data[fname] for fname in self.input_fields]
        for fname in self.cols_to_drop:
            del data[fname]
        return data


class TargetDimIndicator(SimpleTransformation):
    """
    Label-encoding of the target dimensions.
    """

    @validated()
    def __init__(self, field_name: str, target_field: str) -> None:
        self.field_name = field_name
        self.target_field = target_field

    def transform(self, data: DataEntry) -> DataEntry:
        data[self.field_name] = np.arange(0, data[self.target_field].shape[0])
        return data


class SampleTargetDim(FlatMapTransformation):
    """
    Samples random dimensions from the target at training time.
    """

    @validated()
    def __init__(
        self,
        field_name: str,
        target_field: str,
        observed_values_field: str,
        num_samples: int,
        shuffle: bool = True,
    ) -> None:
        super().__init__()

        self.field_name = field_name
        self.target_field = target_field
        self.observed_values_field = observed_values_field
        self.num_samples = num_samples
        self.shuffle = shuffle

    def flatmap_transform(
        self, data: DataEntry, is_train: bool
    ) -> Iterator[DataEntry]:
        if not is_train:
            yield data
        else:
            # (target_dim,)
            target_dimensions = data[self.field_name]

            if self.shuffle:
                np.random.shuffle(target_dimensions)

            target_dimensions = target_dimensions[: self.num_samples]

            data[self.field_name] = target_dimensions
            # (seq_len, target_dim) -> (seq_len, num_samples)

            for field in [
                f"past_{self.target_field}",
                f"future_{self.target_field}",
                f"past_{self.observed_values_field}",
                f"future_{self.observed_values_field}",
            ]:
                data[field] = data[field][:, target_dimensions]

            yield data


class CDFtoGaussianTransform(MapTransformation):
    """
    Marginal transformation that transforms the target via an empirical CDF to
    a standard gaussian as described here: https://arxiv.org/abs/1910.03002.

    To be used in conjunction with a multivariate gaussian to from a copula.
    Note that this transformation is currently intended for multivariate
    targets only.
    """

    @validated()
    def __init__(
        self,
        target_dim: int,
        target_field: str,
        observed_values_field: str,
        cdf_suffix="_cdf",
        max_context_length: Optional[int] = None,
        dtype: Type = np.float32,
    ) -> None:
        """
        Constructor for CDFtoGaussianTransform.

        Parameters
        ----------
        target_dim
            Dimensionality of the target.
        target_field
            Field that will be transformed.
        observed_values_field
            Field that indicates observed values.
        cdf_suffix
            Suffix to mark the field with the transformed target.
        max_context_length
            Sets the maximum context length for the empirical CDF.
        dtype
            numpy dtype of output.
        """
        self.target_field = target_field
        self.past_target_field = "past_" + self.target_field
        self.future_target_field = "future_" + self.target_field
        self.past_observed_field = f"past_{observed_values_field}"
        self.sort_target_field = f"past_{target_field}_sorted"
        self.slopes_field = "slopes"
        self.intercepts_field = "intercepts"
        self.cdf_suffix = cdf_suffix
        self.max_context_length = max_context_length
        self.target_dim = target_dim
        self.dtype = dtype

    def map_transform(self, data: DataEntry, is_train: bool) -> DataEntry:
        self._preprocess_data(data, is_train=is_train)
        self._calc_pw_linear_params(data)

        for target_field in [self.past_target_field, self.future_target_field]:
            data[target_field + self.cdf_suffix] = self.standard_gaussian_ppf(
                self._empirical_cdf_forward_transform(
                    data[self.sort_target_field],
                    data[target_field],
                    data[self.slopes_field],
                    data[self.intercepts_field],
                )
            )
        return data

    def _preprocess_data(self, data: DataEntry, is_train: bool):
        """
        Performs several preprocess operations for computing the empirical CDF.
        1) Reshaping the data. 2) Normalizing the target length. 3) Adding
        noise to avoid zero slopes (training only) 4) Sorting the target to
        compute the empirical CDF.

        Parameters
        ----------
        data
            DataEntry with input data.
        is_train
            if is_train is True, this function adds noise to the target to
            avoid zero slopes in the piece-wise linear function.
        Returns
        -------
        """
        # (target_length, target_dim)
        past_target_vec = data[self.past_target_field].copy()

        # pick only observed values
        target_length, target_dim = past_target_vec.shape

        # (target_length, target_dim)
        past_observed = (data[self.past_observed_field] > 0) * (
            data["past_is_pad"].reshape((-1, 1)) == 0
        )
        assert past_observed.ndim == 2
        assert target_dim == self.target_dim

        past_target_vec = past_target_vec[past_observed.min(axis=1)]

        assert past_target_vec.ndim == 2
        assert past_target_vec.shape[1] == self.target_dim

        expected_length = (
            target_length
            if self.max_context_length is None
            else self.max_context_length
        )

        if target_length != expected_length:
            # Fills values in the case where past_target_vec.shape[-1] <
            # target_length
            # as dataset.loader.BatchBuffer does not support varying shapes
            past_target_vec = CDFtoGaussianTransform._fill(
                past_target_vec, expected_length
            )

        # sorts along the time dimension to compute empirical CDF of each
        # dimension
        if is_train:
            past_target_vec = self._add_noise(past_target_vec).astype(
                self.dtype
            )

        past_target_vec.sort(axis=0)

        assert past_target_vec.shape == (expected_length, self.target_dim)

        data[self.sort_target_field] = past_target_vec

    def _calc_pw_linear_params(self, data: DataEntry):
        """
        Calculates the piece-wise linear parameters to interpolate between the
        observed values in the empirical CDF.

        Once current limitation is that we use a zero slope line as the last
        piece. Thus, we cannot forecast anything higher than the highest
        observed value.

        Parameters
        ----------
        data
            Input data entry containing a sorted target field.

        Returns
        -------
        """
        sorted_target = data[self.sort_target_field]
        sorted_target_length, target_dim = sorted_target.shape

        inv_len = 1.0 / float(sorted_target_length)
        quantiles = (
            np.arange(sorted_target_length, dtype=np.float64)[:, None]
            * inv_len
        )

        x_diff = np.diff(sorted_target, axis=0)

        # Calculate slopes of the pw-linear pieces without divide-by-zero on ties.
        slopes = np.zeros((sorted_target_length, target_dim), dtype=np.float64)
        np.divide(inv_len, x_diff, out=slopes[:-1], where=(x_diff != 0.0))

        # Calculate intercepts of the pw-linear pieces.
        intercepts = quantiles - slopes * sorted_target

        # Populate new fields with the piece-wise linear parameters.
        data[self.slopes_field] = slopes.astype(self.dtype)
        data[self.intercepts_field] = intercepts.astype(self.dtype)

    def _empirical_cdf_forward_transform(
        self,
        sorted_values: np.ndarray,
        values: np.ndarray,
        slopes: np.ndarray,
        intercepts: np.ndarray,
    ) -> np.ndarray:
        """
        Applies the empirical CDF forward transformation.

        Parameters
        ----------
        sorted_values
            Sorted target vector.
        values
            Values (real valued) that will be transformed to empirical CDF
            values.
        slopes
            Slopes of the piece-wise linear function.
        intercepts
            Intercepts of the piece-wise linear function.

        Returns
        -------
        quantiles
            Empirical CDF quantiles in [0, 1] interval with winsorized cutoff.
        """
        m = sorted_values.shape[0]
        quantiles = self._forward_transform(
            sorted_values, values, slopes, intercepts
        )

        quantiles = np.clip(
            quantiles, self.winsorized_cutoff(m), 1 - self.winsorized_cutoff(m)
        )
        return quantiles

    @staticmethod
    def _add_noise(x: np.ndarray) -> np.ndarray:
        scale_noise = 0.2
        std = np.sqrt(
            (np.square(x - x.mean(axis=1, keepdims=True))).mean(
                axis=1, keepdims=True
            )
        )
        noise = np.random.normal(
            loc=np.zeros_like(x), scale=np.ones_like(x) * std * scale_noise
        )
        x = x + noise
        return x

    @staticmethod
    def _search_sorted(
        sorted_vec: np.ndarray, to_insert_vec: np.ndarray
    ) -> np.ndarray:
        """
        Finds the indices of the active piece-wise linear function.

        Parameters
        ----------
        sorted_vec
            Sorted target vector.
        to_insert_vec
            Vector for which the indicies of the active linear functions
            will be computed

        Returns
        -------
        indices
            Indices mapping to the active linear function.
        """
        indices_left = np.searchsorted(sorted_vec, to_insert_vec, side="left")
        indices_right = np.searchsorted(
            sorted_vec, to_insert_vec, side="right"
        )

        indices = indices_left + (indices_right - indices_left) // 2
        indices = indices - 1
        indices = np.minimum(indices, len(sorted_vec) - 1)
        indices[indices < 0] = 0
        return indices

    def _forward_transform(
        self,
        sorted_vec: np.ndarray,
        target: np.ndarray,
        slopes: np.ndarray,
        intercepts: np.ndarray,
    ) -> np.ndarray:
        """
        Applies the forward transformation to the marginals of the multivariate
        target. Target (real valued) -> empirical cdf [0, 1]

        Parameters
        ----------
        sorted_vec
            Sorted (past) target vector.
        target
            Target that will be transformed.
        slopes
            Slopes of the piece-wise linear function.
        intercepts
            Intercepts of the piece-wise linear function

        Returns
        -------
        transformed_target
            Transformed target vector.
        """
        target_dim = sorted_vec.shape[1]
        num_sorted = sorted_vec.shape[0]
        num_target = target.shape[0]
        if num_sorted == 0 or num_target == 0 or target_dim == 0:
            return np.empty((num_target, target_dim), dtype=slopes.dtype)

        # Contiguous (D, T) layout enables cache-friendly flat 1D branchless binary search
        # across all dimensions simultaneously without a Python loop over target_dim.
        sv_t = np.ascontiguousarray(sorted_vec.T)
        sv_flat = sv_t.ravel()
        tgt_t = np.ascontiguousarray(target.T)
        slopes_flat = np.ascontiguousarray(slopes.T).ravel()
        intercepts_flat = np.ascontiguousarray(intercepts.T).ravel()
        row_off = (np.arange(target_dim, dtype=np.intp) * num_sorted)[:, None]

        pos = np.zeros((target_dim, num_target), dtype=np.int32)
        cand = np.empty((target_dim, num_target), dtype=np.int32)
        flat_idx = np.empty((target_dim, num_target), dtype=np.intp)
        cond = np.empty((target_dim, num_target), dtype=np.bool_)
        in_b = np.empty((target_dim, num_target), dtype=np.bool_)

        step = 1 << (num_sorted.bit_length() - 1)
        first = True
        while step:
            if first:
                vals = sv_t[:, step - 1 : step]
                np.less(vals, tgt_t, out=cond)
                np.add(pos, step, out=pos, where=cond)
                first = False
            else:
                np.add(pos, step - 1, out=cand)
                np.less(cand, num_sorted, out=in_b)
                np.multiply(cand, in_b, out=cand)
                np.add(row_off, cand, out=flat_idx)
                vals = sv_flat[flat_idx]
                np.less(vals, tgt_t, out=cond)
                np.logical_and(cond, in_b, out=cond)
                np.add(pos, step, out=pos, where=cond)
            step >>= 1

        # Resolve ties identically to searchsorted(left) + (right - left) // 2 - 1.
        if num_sorted > 1 and not bool(np.all(sv_t[:, 1:] > sv_t[:, :-1])):
            np.less(pos, num_sorted, out=in_b)
            np.multiply(pos, in_b, out=cand)
            np.add(row_off, cand, out=flat_idx)
            np.equal(sv_flat[flat_idx], tgt_t, out=cond)
            np.logical_and(cond, in_b, out=cond)
            pos -= 1
            if np.any(cond):
                rows, cols = np.nonzero(cond)
                tie_row_off = rows.astype(np.intp) * num_sorted
                tie_vals = tgt_t[rows, cols]
                left = pos[rows, cols] + 1
                lo = left.copy()
                hi = np.full_like(lo, num_sorted)
                while True:
                    active = lo < hi
                    if not np.any(active):
                        break
                    mid = (lo + hi) >> 1
                    mid_safe = np.where(active, mid, 0)
                    gt = active & (sv_flat[tie_row_off + mid_safe] > tie_vals)
                    lo = np.where(active, np.where(gt, lo, mid + 1), lo)
                    hi = np.where(active, np.where(gt, mid, hi), hi)
                pos[rows, cols] = left + ((lo - left) >> 1) - 1
        else:
            pos -= 1

        np.clip(pos, 0, num_sorted - 1, out=pos)
        np.add(row_off, pos, out=flat_idx)
        out_t = slopes_flat[flat_idx] * tgt_t
        out_t += intercepts_flat[flat_idx]
        return np.ascontiguousarray(out_t.T)

    @staticmethod
    def standard_gaussian_cdf(x: np.ndarray) -> np.ndarray:
        u = x / _SQRT_2
        return (erf(u) + 1.0) / 2.0

    @staticmethod
    def standard_gaussian_ppf(y: np.ndarray) -> np.ndarray:
        y_clipped = np.clip(y, a_min=1.0e-6, a_max=1.0 - 1.0e-6)
        return np.sqrt(2.0) * erfinv(2.0 * y_clipped - 1.0)

    @staticmethod
    def winsorized_cutoff(m: float) -> float:
        """
        Apply truncation to the empirical CDF estimator to reduce variance as
        described here: https://arxiv.org/abs/0903.0649.

        Parameters
        ----------
        m
            Input empirical CDF value.

        Returns
        -------
        res
            Truncated empirical CDf value.
        """
        res = 1 / (4 * m**0.25 * np.sqrt(3.14 * np.log(m)))
        assert 0 < res < 1
        return res

    @staticmethod
    def _fill(target: np.ndarray, expected_length: int) -> np.ndarray:
        """
        Makes sure target has at least expected_length time-units by repeating
        it or using zeros.

        Parameters
        ----------
        target : shape (seq_len, dim)
        expected_length

        Returns
        -------
            array of shape (target_length, dim)
        """

        current_length, target_dim = target.shape
        if current_length == 0:
            # todo handle the case with no observation better,
            # we could use dataset statistics but for now we use zeros
            filled_target = np.zeros((expected_length, target_dim))
        elif current_length < expected_length:
            filled_target = np.vstack(
                [target for _ in range(expected_length // current_length + 1)]
            )
            filled_target = filled_target[:expected_length]
        elif current_length > expected_length:
            filled_target = target[-expected_length:]
        else:
            filled_target = target

        assert filled_target.shape == (expected_length, target_dim)

        return filled_target


def cdf_to_gaussian_forward_transform(
    input_batch: DataEntry, outputs: np.ndarray
) -> np.ndarray:
    """
    Forward transformation of the CDFtoGaussianTransform.

    Parameters
    ----------
    input_batch
        Input data to the predictor.
    outputs
        Predictor outputs.
    Returns
    -------
    outputs
        Forward transformed outputs.
    """

    batch_target_sorted = np.ascontiguousarray(
        tensor_to_numpy(input_batch["past_target_sorted"])
    )
    slopes = np.ascontiguousarray(tensor_to_numpy(input_batch["slopes"]))
    intercepts = np.ascontiguousarray(
        tensor_to_numpy(input_batch["intercepts"])
    )
    num_timesteps = batch_target_sorted.shape[1]
    max_idx = num_timesteps - 1

    batch_size, samples, _, target_dim = outputs.shape
    if outputs.size == 0:
        return outputs

    sv_flat = batch_target_sorted.ravel()
    sl_flat = slopes.ravel()
    ic_flat = intercepts.ravel()
    b_off = (
        np.arange(batch_size, dtype=np.intp) * (num_timesteps * target_dim)
    )[:, None, None]
    d_off = np.arange(target_dim, dtype=np.intp)[None, None, :]

    inplace = isinstance(outputs, np.ndarray) and outputs.flags.writeable
    if not inplace:
        outputs = outputs.copy()

    # Process one L2-resident sample slice at a time with hoisted conversions and
    # 1D flat gathers, avoiding divide-by-zero when slopes == 0.
    res_dtype = np.result_type(outputs.dtype, slopes.dtype, intercepts.dtype)
    for sample_index in range(samples):
        x = outputs[:, sample_index, :, :]
        cdf_all = CDFtoGaussianTransform.standard_gaussian_cdf(x)
        indices = np.floor(cdf_all * num_timesteps)
        np.clip(indices, 0, max_idx, out=indices)
        flat_indices = indices.astype(np.intp, copy=False)
        flat_indices *= target_dim
        flat_indices += b_off
        flat_indices += d_off

        s_g = sl_flat[flat_indices]
        i_g = ic_flat[flat_indices]
        t_g = sv_flat[flat_indices]

        nz = s_g != 0.0
        res = t_g.astype(res_dtype, copy=False)
        np.divide(cdf_all - i_g, s_g, out=res, where=nz)
        x[...] = res

    return outputs


class ToIntervalSizeFormat(FlatMapTransformation):
    """
    Convert a sparse univariate time series to the `interval-size` format,
    i.e., a two dimensional time series where the first dimension corresponds
    to the time since last positive value (1-indexed), and the second dimension
    corresponds to the size of the demand. This format is used often in the
    intermittent demand literature, where predictions are performed on this
    "dense" time series, e.g., as in Croston's method.

    As an example, the time series `[0, 0, 1, 0, 3, 2, 0, 4]` is converted into
    the 2-dimensional time series `[[3, 2, 1, 2], [1, 3, 2, 4]]`, with a
    shape (2, M) where M denotes the number of non-zero items in the time
    series.

    Parameters
    ----------
    target_field
        The target field to be converted, containing a univariate and sparse
        time series
    drop_empty
        If True, all-zero time series will be dropped.
    discard_first
        If True, the first element in the converted dense series will be
        dropped, replacing the target with a (2, M-1) tet instead. This can be
        used when the first 'inter-demand' time is not well-defined. e.g.,
        when the true starting index of the time series is not known.
    """

    @validated()
    def __init__(
        self,
        target_field: str,
        drop_empty: bool = False,
        discard_first: bool = False,
    ) -> None:
        super().__init__()

        self.target_field = target_field
        self.drop_empty = drop_empty
        self.discard_first = discard_first

    def _process_sparse_time_sample(self, a: List) -> Tuple[List, List]:
        array = np.array(a)
        (non_zero_index,) = np.nonzero(array)

        if len(non_zero_index) == 0:
            return [], []

        times = np.diff(non_zero_index, prepend=-1.0).tolist()
        sizes = array[non_zero_index].tolist()

        if self.discard_first:
            return times[1:], sizes[1:]
        return times, sizes

    def flatmap_transform(
        self, data: DataEntry, is_train: bool
    ) -> Iterator[DataEntry]:
        target = data[self.target_field]

        times, sizes = self._process_sparse_time_sample(target)

        if len(times) > 0 or not self.drop_empty:
            data[self.target_field] = [times, sizes]
            yield data


class QuantizeMeanScaled(SimpleTransformation):
    """
    Rescale and quantize the target variable. Requires `past_target_field`, and
    `future_target_field` to be present.

    The mean absolute value of the past_target is used to rescale
    past_target and future_target. Then the bin_edges are used to quantize
    the rescaled target.

    The calculated scale is stored in the `scale_field`.

    Parameters
    ----------
    bin_edges
        The bin edges for quantization.
    past_target_field, optional
        The field name that contains `past_target`,
        by default "past_target"
    past_observed_values_field, optional
        The field name that contains `past_observed_values`,
        by default "past_observed_values"
    future_target_field, optional
        The field name that contains `future_target`,
        by default "future_target"
    scale_field, optional
        The field name where scale will be stored,
        by default "scale"
    """

    @validated()
    def __init__(
        self,
        bin_edges: List[float],
        past_target_field: str = "past_target",
        past_observed_values_field: str = "past_observed_values",
        future_target_field: str = "future_target",
        scale_field: str = "scale",
    ):
        self.bin_edges = np.array(bin_edges)
        self.future_target_field = future_target_field
        self.past_target_field = past_target_field
        self.past_observed_values_field = past_observed_values_field
        self.scale_field = scale_field

    def transform(self, data: DataEntry) -> DataEntry:
        target = data[self.past_target_field]
        weights = data.get(
            self.past_observed_values_field, np.ones_like(target)
        )
        m = np.sum(np.abs(target) * weights) / np.sum(weights)
        scale = m if m > 0 else 1.0
        data[self.future_target_field] = np.digitize(
            data[self.future_target_field] / scale,
            bins=self.bin_edges,
            right=False,
        )
        data[self.past_target_field] = np.digitize(
            data[self.past_target_field] / scale,
            bins=self.bin_edges,
            right=False,
        )
        data[self.scale_field] = np.array([scale], dtype=np.float32)
        return data
