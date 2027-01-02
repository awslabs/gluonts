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

from functools import lru_cache
from types import FunctionType
from typing import Dict, List, Optional, Tuple, Type, Union

import numpy as np
import pandas as pd
from pandas.tseries.offsets import (
    BaseOffset,
    Day,
    Hour,
    Micro,
    Milli,
    Minute,
    MonthEnd,
    Nano,
    QuarterEnd,
    Second,
    Week,
    YearEnd,
)

from gluonts.core.component import validated
from gluonts.dataset.common import DataEntry
from gluonts.dataset.field_names import FieldName
from gluonts.time_feature import (
    TimeFeature,
    day_of_month,
    day_of_week,
    day_of_year,
    hour_of_day,
    minute_of_hour,
    month_of_year,
    second_of_minute,
    week_of_year,
)
from gluonts.util import freq_to_offset

from ._base import MapTransformation, SimpleTransformation


def target_transformation_length(
    target: np.ndarray, pred_length: int, is_train: bool
) -> int:
    return target.shape[-1] + (0 if is_train else pred_length)


class MissingValueImputation:
    """
    The parent class for all the missing value imputation classes.

    You can just implement your own inheriting this class.
    """

    @validated()
    def __init__(self) -> None:
        pass

    def __call__(self, values: np.ndarray) -> np.ndarray:
        """

        Parameters
        ----------
        values : the array of values with or without nans

        Returns
        -------
        values : the array of values with the nans replaced according to the
          method used.

        """
        raise NotImplementedError()


class LeavesMissingValues(MissingValueImputation):
    """
    Just leaves the missing values untouched.
    """

    def __call__(self, values: np.ndarray) -> np.ndarray:
        return values


class DummyValueImputation(MissingValueImputation):
    """
    This class replaces all the missing values with the same dummy value given
    in advance.
    """

    @validated()
    def __init__(self, dummy_value: float = 0.0) -> None:
        self.dummy_value = dummy_value

    def __call__(self, values: np.ndarray) -> np.ndarray:
        nan_indices = np.where(np.isnan(values))
        values[nan_indices] = self.dummy_value
        return values


class MeanValueImputation(MissingValueImputation):
    """
    This class replaces all the missing values with the mean of the non missing
    values.

    Careful this is not a 'causal' method in the sense that it leaks
    information about the furture in the imputation. You may prefer to use
    CausalMeanValueImputation instead.
    """

    def __call__(self, values: np.ndarray) -> np.ndarray:
        if len(values) == 1 or np.isnan(values).all():
            return DummyValueImputation()(values)
        nan_indices = np.where(np.isnan(values))
        values[nan_indices] = np.nanmean(values)
        return values


class LastValueImputation(MissingValueImputation):
    """
    This class replaces each missing value with the last value that was not
    missing.

    (If the first values are missing, they are replaced by the closest non
    missing value.)
    """

    def __call__(self, values: np.ndarray) -> np.ndarray:
        if len(values) == 1 or np.isnan(values).all():
            return DummyValueImputation()(values)
        values = np.expand_dims(values, axis=0)

        mask = np.isnan(values)
        idx = np.where(~mask, np.arange(mask.shape[1]), 0)
        np.maximum.accumulate(idx, axis=1, out=idx)
        out = values[np.arange(idx.shape[0])[:, None], idx]

        values = np.squeeze(out)
        # in case we need to replace nan at the start of the array
        mask = np.isnan(values)
        values[mask] = np.interp(
            np.flatnonzero(mask), np.flatnonzero(~mask), values[~mask]
        )

        return values


class CausalMeanValueImputation(MissingValueImputation):
    """
    This class replaces each missing value with the average of all the values
    up to this point.

    (If the first values are missing, they are replaced by the closest non
    missing value.)
    """

    def __call__(self, values: np.ndarray) -> np.ndarray:
        if len(values) == 1 or np.isnan(values).all():
            return DummyValueImputation()(values)
        mask = np.isnan(values)

        # we cannot compute the mean with this method if there are nans so we
        # do a temporary fix of the nan just for the mean computation using
        # this:
        last_value_imputation = LastValueImputation()
        value_no_nans = last_value_imputation(values)

        # We do the cumulative sum shifted by one indices:
        adjusted_values_to_causality = np.concatenate(
            (np.repeat(0.0, 1), value_no_nans[:-1])
        )
        cumsum = np.cumsum(adjusted_values_to_causality)

        # We get the indices of the elements shifted by one indices:
        indices = np.linspace(0, len(value_no_nans) - 1, len(value_no_nans))

        ar_res = cumsum / indices.astype(float)
        values[mask] = ar_res[mask]

        # make sure that we do not leave the potential nan in the first
        # position:
        values[0] = value_no_nans[0]

        return values


class RollingMeanValueImputation(MissingValueImputation):
    """
    This class replaces each missing value with the average of all the last
    window_size (default=10) values.

    (If the first values are missing, they are replaced by the closest non
    missing value.)
    """

    @validated()
    def __init__(self, window_size: int = 10) -> None:
        self.window_size = 1 if window_size < 1 else window_size

    def __call__(self, values: np.ndarray) -> np.ndarray:
        if len(values) == 1 or np.isnan(values).all():
            return DummyValueImputation()(values)
        mask = np.isnan(values)

        # we cannot compute the mean with this method if there are nans so we
        # do a temporary fix of the nan just for the mean computation using
        # this:
        last_value_imputation = LastValueImputation()
        value_no_nans = last_value_imputation(values)

        adjusted_values_to_causality = np.concatenate(
            (
                np.repeat(value_no_nans[0], self.window_size + 1),
                value_no_nans[:-1],
            )
        )

        cumsum = np.cumsum(adjusted_values_to_causality)

        ar_res = (
            cumsum[self.window_size :] - cumsum[: -self.window_size]
        ) / float(self.window_size)

        values[mask] = ar_res[mask]

        # make sure that we do not leave the potential nan in the first
        # position:
        values[0] = value_no_nans[0]

        return values


class AddObservedValuesIndicator(SimpleTransformation):
    """
    Replaces missing values in a numpy array (NaNs) with a dummy value and adds
    an "observed"-indicator that is ``1`` when values are observed and ``0``
    when values are missing.

    Parameters
    ----------
    target_field
        Field for which missing values will be replaced
    output_field
        Field name to use for the indicator
    imputation_method
        One of the methods from ImputationStrategy. If set to None, no
        imputation is done and only the indicator is included.
    """

    @validated()
    def __init__(
        self,
        target_field: str,
        output_field: str,
        imputation_method: Optional[
            MissingValueImputation
        ] = DummyValueImputation(0.0),
        dtype: Type = np.float32,
    ) -> None:
        self.target_field = target_field
        self.output_field = output_field
        self.dtype = dtype
        self.imputation_method = imputation_method

    def transform(self, data: DataEntry) -> DataEntry:
        value = data[self.target_field]
        nan_entries = np.isnan(value)

        if self.imputation_method is not None:
            if nan_entries.any():
                value = value.copy()
                data[self.target_field] = self.imputation_method(value)

        data[self.output_field] = np.invert(
            nan_entries, out=nan_entries
        ).astype(self.dtype, copy=False)
        return data


class AddConstFeature(MapTransformation):
    """
    Expands a `const` value along the time axis as a dynamic feature, where the
    T-dimension is defined as the sum of the `pred_length` parameter and the
    length of a time series specified by the `target_field`.

    If `is_train=True` the feature matrix has the same length as the `target`
    field. If `is_train=False` the feature matrix has length
    `len(target) + pred_length`.

    Parameters
    ----------
    output_field
        Field name for output.
    target_field
        Field containing the target array. The length of this array will be
        used.
    pred_length
        Prediction length (this is necessary since features have to be
        available in the future)
    const
        Constant value to use.
    dtype
        Numpy dtype to use for resulting array.
    """

    @validated()
    def __init__(
        self,
        output_field: str,
        target_field: str,
        pred_length: int,
        const: float = 1.0,
        dtype: Type = np.float32,
    ) -> None:
        self.pred_length = pred_length
        self.const = const
        self.dtype = dtype
        self.output_field = output_field
        self.target_field = target_field

    def map_transform(self, data: DataEntry, is_train: bool) -> DataEntry:
        length = target_transformation_length(
            data[self.target_field], self.pred_length, is_train=is_train
        )
        data[self.output_field] = self.const * np.ones(
            shape=(1, length), dtype=self.dtype
        )
        return data


_MOD400_DAYS = 146097
_CIVIL_EPOCH_OFFSET = 719468
_D5_DOW, _D5_DOM, _D5_DOY, _D5_MOY, _D5_WOY = range(5)

_DAYS_IN_MONTH = np.array(
    [0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int64
)
_DAYS_IN_MONTH_LEAP = np.array(
    [0, 31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.int64
)

_TIME_FEATURE_TO_CODE: Dict[object, int] = {
    day_of_month: _D5_DOM,
    day_of_week: _D5_DOW,
    day_of_year: _D5_DOY,
    month_of_year: _D5_MOY,
    week_of_year: _D5_WOY,
}


def _days_from_civil_scalar(y: int, m: int, d: int) -> int:
    if m <= 2:
        y -= 1
    era = y // 400
    yoe = y - era * 400
    doy = (153 * (m + (-3 if m > 2 else 9)) + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - _CIVIL_EPOCH_OFFSET


def _days_from_civil_vec(
    y: np.ndarray, m: np.ndarray, d: np.ndarray
) -> np.ndarray:
    y_adj = y - (m <= 2)
    era = y_adj // 400
    yoe = y_adj - era * 400
    mp = m + np.where(m > 2, -3, 9)
    doy = (153 * mp + 2) // 5 + d - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - _CIVIL_EPOCH_OFFSET


# Exact 400-year Gregorian calendar ring tables (Z / 146097Z), lazily built per dtype.
@lru_cache(maxsize=4)
def _get_ring_tables(dtype: np.dtype) -> Dict[str, np.ndarray]:
    t_z = np.arange(_MOD400_DAYS, dtype=np.int64) - (
        _CIVIL_EPOCH_OFFSET % _MOD400_DAYS
    )
    z_s = t_z + _CIVIL_EPOCH_OFFSET
    era = z_s // _MOD400_DAYS
    doe = z_s - era * _MOD400_DAYS
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    doy_mar = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy_mar + 2) // 153
    d = doy_mar - (153 * mp + 2) // 5 + 1
    m = mp + np.where(mp < 10, 3, -9)
    y = yoe + era * 400 + (m <= 2)
    is_leap = (y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0))
    doy = np.where(m >= 3, doy_mar + 60 + is_leap, doy_mar - 305)
    dow = (t_z + 3) % 7

    thu = t_z + (3 - dow)
    thu_s = thu + _CIVIL_EPOCH_OFFSET
    thu_era = thu_s // _MOD400_DAYS
    thu_doe = thu_s - thu_era * _MOD400_DAYS
    thu_yoe = (
        thu_doe - thu_doe // 1460 + thu_doe // 36524 - thu_doe // 146096
    ) // 365
    thu_doy_mar = thu_doe - (365 * thu_yoe + thu_yoe // 4 - thu_yoe // 100)
    thu_mp = (5 * thu_doy_mar + 2) // 153
    thu_m = thu_mp + np.where(thu_mp < 10, 3, -9)
    thu_y = thu_yoe + thu_era * 400 + (thu_m <= 2)
    thu_leap = (thu_y % 4 == 0) & ((thu_y % 100 != 0) | (thu_y % 400 == 0))
    thu_doy = np.where(
        thu_m >= 3, thu_doy_mar + 60 + thu_leap, thu_doy_mar - 305
    )
    jan1_dow = (4 - thu_doy) % 7
    wk = 1 + (thu_doy - (1 + (3 - jan1_dow) % 7)) // 7

    d5 = np.ascontiguousarray(
        np.column_stack(
            [
                dow / 6.0 - 0.5,
                (d - 1) / 30.0 - 0.5,
                (doy - 1) / 365.0 - 0.5,
                (m - 1) / 11.0 - 0.5,
                (wk - 1) / 52.0 - 0.5,
            ]
        ),
        dtype=dtype,
    )
    tables = {
        "d5": d5,
        "d5_t": np.ascontiguousarray(d5.T),
        "m12": (np.arange(12, dtype=np.float64) / 11.0 - 0.5).astype(dtype),
        "h24": (np.arange(24, dtype=np.float64) / 23.0 - 0.5).astype(dtype),
        "m60": (np.arange(60, dtype=np.float64) / 59.0 - 0.5).astype(dtype),
        "s60": (np.arange(60, dtype=np.float64) / 59.0 - 0.5).astype(dtype),
    }
    for arr in tables.values():
        arr.flags.writeable = False
    return tables


def _get_ring_table(kind: str, dtype: np.dtype) -> np.ndarray:
    return _get_ring_tables(dtype)[kind]


def _fill_repeated_blocks(
    row: np.ndarray, pattern: np.ndarray, offset: int, length: int
) -> None:
    period = len(pattern)
    if offset:
        first_len = min(period - offset, length)
        row[:first_len] = pattern[offset : offset + first_len]
        if length <= first_len:
            return
        rem_len = length - first_len
        q, r = divmod(rem_len, period)
        if q:
            row[first_len : first_len + q * period].reshape(q, period)[
                :
            ] = pattern
        if r:
            row[length - r :] = pattern[:r]
    else:
        q, r = divmod(length, period)
        if q:
            row[: q * period].reshape(q, period)[:] = pattern
        if r:
            row[length - r :] = pattern[:r]


class AddTimeFeatures(MapTransformation):
    """
    Adds a set of time features.

    If `is_train=True` the feature matrix has the same length as the `target`
    field. If `is_train=False` the feature matrix has length
    `len(target) + pred_length`

    Parameters
    ----------
    start_field
        Field with the start time stamp of the time series
    target_field
        Field with the array containing the time series values
    output_field
        Field name for result.
    time_features
        list of time features to use.
    pred_length
        Prediction length
    """

    @validated()
    def __init__(
        self,
        start_field: str,
        target_field: str,
        output_field: str,
        time_features: List[TimeFeature],
        pred_length: int,
        dtype: Type = np.float32,
    ) -> None:
        self.date_features = time_features
        self.pred_length = pred_length
        self.start_field = start_field
        self.target_field = target_field
        self.output_field = output_field
        self.dtype = dtype

        self._fast_dtype: Optional[np.dtype] = None
        self._fast_plan: Optional[
            Tuple[
                int,
                Optional[int],
                Optional[int],
                Optional[int],
                Tuple[Tuple[int, int], ...],
            ]
        ] = None
        np_dtype = np.dtype(dtype)
        if np_dtype in (np.dtype(np.float32), np.dtype(np.float64)):
            daily_pairs: List[Tuple[int, int]] = []
            sec_row: Optional[int] = None
            min_row: Optional[int] = None
            hour_row: Optional[int] = None
            valid = True
            for row_idx, feat in enumerate(time_features):
                if feat is hour_of_day and hour_row is None:
                    hour_row = row_idx
                elif feat is minute_of_hour and min_row is None:
                    min_row = row_idx
                elif feat is second_of_minute and sec_row is None:
                    sec_row = row_idx
                elif isinstance(feat, FunctionType):
                    code = _TIME_FEATURE_TO_CODE.get(feat)
                    if code is None:
                        valid = False
                        break
                    daily_pairs.append((row_idx, code))
                else:
                    valid = False
                    break
            if valid:
                self._fast_dtype = np_dtype
                self._fast_plan = (
                    len(time_features),
                    sec_row,
                    min_row,
                    hour_row,
                    tuple(daily_pairs),
                )

    def _fast_map_transform(
        self, start: pd.Period, length: int
    ) -> Optional[np.ndarray]:
        plan = self._fast_plan
        if plan is None or length < 0 or not isinstance(start, pd.Period):
            return None

        n_feats, sec_row, min_row, hour_row, daily_pairs = plan
        dtype = self._fast_dtype
        assert dtype is not None
        if length == 0:
            return np.empty((n_feats, 0), dtype=dtype)

        freq = start.freq
        n = freq.n

        if isinstance(freq, Hour):
            if n == 1:
                d0, rem0 = divmod(start.ordinal, 24)
                first_len = min(24 - rem0, length)
                out = np.empty((n_feats, length), dtype=dtype)

                if sec_row is not None:
                    out[sec_row].fill(-0.5)
                if min_row is not None:
                    out[min_row].fill(-0.5)
                if hour_row is not None:
                    _fill_repeated_blocks(
                        out[hour_row],
                        _get_ring_table("h24", dtype),
                        rem0,
                        length,
                    )

                # Block-broadcast daily features: gather once per calendar day.
                if daily_pairs:
                    d5 = _get_ring_table("d5", dtype)
                    idx0 = (d0 + _CIVIL_EPOCH_OFFSET) % _MOD400_DAYS
                    row0 = d5[idx0]
                    k_daily = len(daily_pairs)
                    first_row = daily_pairs[0][0]
                    cols = [c for _, c in daily_pairs]
                    contiguous_rows = daily_pairs[-1][
                        0
                    ] - first_row + 1 == k_daily and all(
                        daily_pairs[j][0] == first_row + j
                        for j in range(k_daily)
                    )
                    prefix_cols = contiguous_rows and cols == list(
                        range(k_daily)
                    )
                    if prefix_cols:
                        out[
                            first_row : first_row + k_daily, :first_len
                        ] = row0[:k_daily, None]
                        if length > first_len:
                            rem_len = length - first_len
                            q, r = divmod(rem_len, 24)
                            if q:
                                idx = (
                                    d0
                                    + 1
                                    + np.arange(q, dtype=np.int64)
                                    + _CIVIL_EPOCH_OFFSET
                                )
                                idx %= _MOD400_DAYS
                                out[
                                    first_row : first_row + k_daily,
                                    first_len : first_len + q * 24,
                                ].reshape(k_daily, q, 24)[:] = d5[
                                    idx, :k_daily
                                ].T[:, :, None]
                            if r:
                                idx_r = (
                                    d0 + 1 + q + _CIVIL_EPOCH_OFFSET
                                ) % _MOD400_DAYS
                                out[
                                    first_row : first_row + k_daily,
                                    length - r :,
                                ] = d5[idx_r, :k_daily, None]
                    else:
                        for row_idx, d5_col in daily_pairs:
                            out[row_idx, :first_len] = row0[d5_col]
                        if length > first_len:
                            rem_len = length - first_len
                            q, r = divmod(rem_len, 24)
                            if q:
                                idx = (
                                    d0
                                    + 1
                                    + np.arange(q, dtype=np.int64)
                                    + _CIVIL_EPOCH_OFFSET
                                )
                                idx %= _MOD400_DAYS
                                d_block = d5[idx]
                                for row_idx, d5_col in daily_pairs:
                                    out[
                                        row_idx, first_len : first_len + q * 24
                                    ].reshape(q, 24)[:] = d_block[
                                        :, d5_col, None
                                    ]
                            if r:
                                idx_r = (
                                    d0 + 1 + q + _CIVIL_EPOCH_OFFSET
                                ) % _MOD400_DAYS
                                row_r = d5[idx_r]
                                for row_idx, d5_col in daily_pairs:
                                    out[row_idx, length - r :] = row_r[d5_col]
                return out

            ord_arr = start.ordinal + np.arange(length, dtype=np.int64) * n
            z = ord_arr // 24
            idx = z + _CIVIL_EPOCH_OFFSET
            idx %= _MOD400_DAYS
            out = np.empty((n_feats, length), dtype=dtype)
            if sec_row is not None:
                out[sec_row].fill(-0.5)
            if min_row is not None:
                out[min_row].fill(-0.5)
            if hour_row is not None:
                np.take(
                    _get_ring_table("h24", dtype),
                    ord_arr - z * 24,
                    out=out[hour_row],
                )
            if daily_pairs:
                d5_t = _get_ring_table("d5_t", dtype)
                for row_idx, d5_col in daily_pairs:
                    np.take(d5_t[d5_col], idx, out=out[row_idx])
            return out

        if (
            isinstance(freq, Day)
            or isinstance(freq, Week)
            or isinstance(freq, (MonthEnd, QuarterEnd, YearEnd))
        ):
            out = np.empty((n_feats, length), dtype=dtype)
            if sec_row is not None:
                out[sec_row].fill(-0.5)
            if min_row is not None:
                out[min_row].fill(-0.5)
            if hour_row is not None:
                out[hour_row].fill(-0.5)

            if isinstance(freq, (MonthEnd, QuarterEnd, YearEnd)):
                if isinstance(freq, MonthEnd):
                    step_m = n
                elif isinstance(freq, QuarterEnd):
                    step_m = 3 * n
                else:
                    step_m = 12 * n
                ym = (start.year * 12 + (start.month - 1)) + (
                    np.arange(length, dtype=np.int64) * step_m
                )
                moy_rows = [
                    r_idx for r_idx, col in daily_pairs if col == _D5_MOY
                ]
                if moy_rows:
                    m12 = _get_ring_table("m12", dtype)
                    m_idx = ym % 12
                    for moy_row in moy_rows:
                        np.take(m12, m_idx, out=out[moy_row])
                non_moy_pairs = [
                    (r_idx, col)
                    for r_idx, col in daily_pairs
                    if col != _D5_MOY
                ]
                if non_moy_pairs:
                    y = ym // 12
                    m = (ym % 12) + 1
                    is_leap = (y % 4 == 0) & ((y % 100 != 0) | (y % 400 == 0))
                    d = np.where(
                        is_leap, _DAYS_IN_MONTH_LEAP[m], _DAYS_IN_MONTH[m]
                    )
                    z = _days_from_civil_vec(y, m, d)
                    idx = z + _CIVIL_EPOCH_OFFSET
                    idx %= _MOD400_DAYS
                    d5_t = _get_ring_table("d5_t", dtype)
                    for row_idx, d5_col in non_moy_pairs:
                        np.take(d5_t[d5_col], idx, out=out[row_idx])
                return out

            if isinstance(freq, Day):
                z = start.ordinal + np.arange(length, dtype=np.int64) * n
            else:
                st_day = _days_from_civil_scalar(
                    start.year, start.month, start.day
                )
                st_dow = (st_day + 3) % 7
                z0 = st_day + (freq.weekday - st_dow) % 7
                z = z0 + np.arange(length, dtype=np.int64) * (7 * n)

            if daily_pairs:
                idx = z + _CIVIL_EPOCH_OFFSET
                idx %= _MOD400_DAYS
                d5_t = _get_ring_table("d5_t", dtype)
                for row_idx, d5_col in daily_pairs:
                    np.take(d5_t[d5_col], idx, out=out[row_idx])
            return out

        if isinstance(freq, (Minute, Second, Milli, Micro, Nano)):
            if isinstance(freq, Minute):
                div_day, div_hour, div_min, div_sec = 1440, 60, 1, 0
            elif isinstance(freq, Second):
                div_day, div_hour, div_min, div_sec = 86400, 3600, 60, 1
            elif isinstance(freq, Milli):
                div_day, div_hour, div_min, div_sec = (
                    86_400_000,
                    3_600_000,
                    60_000,
                    1_000,
                )
            elif isinstance(freq, Micro):
                div_day, div_hour, div_min, div_sec = (
                    86_400_000_000,
                    3_600_000_000,
                    60_000_000,
                    1_000_000,
                )
            else:
                div_day, div_hour, div_min, div_sec = (
                    86_400_000_000_000,
                    3_600_000_000_000,
                    60_000_000_000,
                    1_000_000_000,
                )

            ord_arr = start.ordinal + np.arange(length, dtype=np.int64) * n
            z = ord_arr // div_day
            idx = z + _CIVIL_EPOCH_OFFSET
            idx %= _MOD400_DAYS
            out = np.empty((n_feats, length), dtype=dtype)
            rem_day = (
                ord_arr - z * div_day
                if (
                    hour_row is not None
                    or min_row is not None
                    or (sec_row is not None and div_sec == 1)
                )
                else None
            )

            h_vals: Optional[np.ndarray] = None
            if hour_row is not None:
                assert rem_day is not None
                h_vals = rem_day // div_hour
                np.take(
                    _get_ring_table("h24", dtype), h_vals, out=out[hour_row]
                )

            if min_row is not None:
                assert rem_day is not None
                if div_min == 1:
                    assert h_vals is not None
                    m_vals = rem_day - h_vals * 60
                else:
                    m_vals = (rem_day // div_min) % 60
                np.take(
                    _get_ring_table("m60", dtype), m_vals, out=out[min_row]
                )

            if sec_row is not None:
                if div_sec == 0:
                    out[sec_row].fill(-0.5)
                else:
                    if div_sec == 1:
                        assert rem_day is not None
                        assert h_vals is not None
                        s_vals = (rem_day - h_vals * div_hour) % 60
                    else:
                        s_vals = (ord_arr // div_sec) % 60
                    np.take(
                        _get_ring_table("s60", dtype), s_vals, out=out[sec_row]
                    )

            if daily_pairs:
                d5_t = _get_ring_table("d5_t", dtype)
                for row_idx, d5_col in daily_pairs:
                    np.take(d5_t[d5_col], idx, out=out[row_idx])
            return out

        return None

    def map_transform(self, data: DataEntry, is_train: bool) -> DataEntry:
        if not self.date_features:
            data[self.output_field] = None
            return data

        start = data[self.start_field]
        length = target_transformation_length(
            data[self.target_field], self.pred_length, is_train=is_train
        )

        if self._fast_plan is not None:
            fast_result = self._fast_map_transform(start, length)
            if fast_result is not None:
                data[self.output_field] = fast_result
                return data

        index = pd.period_range(start, periods=length, freq=start.freq)

        data[self.output_field] = np.vstack(
            [feat(index) for feat in self.date_features]
        ).astype(self.dtype)

        return data


class AddAgeFeature(MapTransformation):
    """
    Adds an 'age' feature to the data_entry.

    The age feature starts with a small value at the start of the time series
    and grows over time.

    If `is_train=True` the age feature has the same length as the `target`
    field.
    If `is_train=False` the age feature has length len(target) + pred_length

    Parameters
    ----------
    target_field
        Field with target values (array) of time series
    output_field
        Field name to use for the output.
    pred_length
        Prediction length
    log_scale
        If set to true the age feature grows logarithmically otherwise linearly
        over time.
    """

    @validated()
    def __init__(
        self,
        target_field: str,
        output_field: str,
        pred_length: int,
        log_scale: bool = True,
        dtype: Type = np.float32,
    ) -> None:
        self.pred_length = pred_length
        self.target_field = target_field
        self.feature_name = output_field
        self.log_scale = log_scale
        self._age_feature = np.zeros(0)
        self.dtype = dtype

    def map_transform(self, data: DataEntry, is_train: bool) -> DataEntry:
        length = target_transformation_length(
            data[self.target_field], self.pred_length, is_train=is_train
        )

        if self.log_scale:
            age = np.log10(2.0 + np.arange(length, dtype=self.dtype))
        else:
            age = np.arange(length, dtype=self.dtype)

        data[self.feature_name] = age.reshape((1, length))

        return data


def _as_timedelta(offset: BaseOffset) -> pd.Timedelta:
    # `pd.Timedelta` can't convert anchored weekly offsets, e.g. `W-SUN`.
    if isinstance(offset, pd.offsets.Week):
        return pd.Timedelta(weeks=offset.n)
    return pd.Timedelta(offset)


class AddAggregateLags(MapTransformation):
    """
    Adds aggregate lags as a feature to the data_entry.

    Aggregates the original time series to a new frequency and selects
    the aggregated lags of interest. It does not use aggregate lags that
    need the last `prediction_length` values to be computed. Therefore
    the transformation is applicable to both training and inference.

    If `is_train=True` the lags have the same length as the `target` field.
    If `is_train=False` the lags have length len(target) + pred_length

    Parameters
    ----------
    target_field
        Field with target values (array) of time series
    output_field
        Field name to use for the output.
    pred_length
        Prediction length.
    base_freq
        Base frequency, i.e., the frequency of the original time series.
    agg_freq
        Aggregate frequency, i.e., the frequency of the aggregate time series.
    agg_lags
        List of aggregate lags given in the aggregate frequency. If some of them
        are invalid (need some of the last `prediction_length` values to be
        computed) they are ignored.
    agg_fun
        Aggregation function. Default is 'mean'.
    """

    @validated()
    def __init__(
        self,
        target_field: str,
        output_field: str,
        pred_length: int,
        base_freq: str,
        agg_freq: str,
        agg_lags: List[int],
        agg_fun: str = "mean",
        dtype: Type = np.float32,
    ) -> None:
        self.pred_length = pred_length
        self.target_field = target_field
        self.feature_name = output_field
        self.base_freq = base_freq
        self.agg_freq = agg_freq
        self.agg_lags = agg_lags
        self.agg_fun = agg_fun
        self.dtype = dtype

        self._base_offset = freq_to_offset(base_freq)
        self.ratio = _as_timedelta(freq_to_offset(agg_freq)) / _as_timedelta(
            self._base_offset
        )
        assert self.ratio.is_integer() and self.ratio >= 1, (
            "The aggregate frequency should be a multiple of the base"
            " frequency."
        )
        self.ratio = int(self.ratio)

        self.half_window = (self.ratio - 1) // 2
        self.valid_lags = [
            x
            for x in self.agg_lags
            if x > (self.pred_length - 1 + self.half_window) / self.ratio
        ]

        if set(self.agg_lags) - set(self.valid_lags):
            print(
                "The aggregate lags"
                f" {set(self.agg_lags) - set(self.valid_lags)} of frequency"
                f" {self.agg_freq} are ignored."
            )

    def map_transform(self, data: DataEntry, is_train: bool) -> DataEntry:
        assert self._base_offset == data["start"].freq

        # convert to pandas Series for easier indexing and aggregation
        if is_train:
            t = data[self.target_field]
        else:
            t = np.concatenate(
                [data[self.target_field], np.zeros(shape=(self.pred_length,))],
                axis=0,
            )

        # convert to pandas Series for easier rolling window aggregation
        t_agg = (pd.Series(t).rolling(self.ratio).agg(self.agg_fun))[
            self.ratio - 1 :
        ]

        # compute the aggregate lags for each time point of the time series
        agg_vals = np.concatenate(
            [
                np.zeros(
                    (max(self.valid_lags) * self.ratio + self.half_window + 1,)
                ),
                t_agg.values,
            ],
            axis=0,
        )
        lags = np.vstack(
            [
                agg_vals[
                    -(l * self.ratio - self.half_window + len(t)) : (
                        -(l * self.ratio - self.half_window)
                        if -(l * self.ratio - self.half_window) != 0
                        else None
                    )
                ]
                for l in self.valid_lags
            ]
        )

        # update the data entry
        data[self.feature_name] = np.nan_to_num(lags)

        assert data[self.feature_name].shape == (
            len(self.valid_lags),
            len(data[self.target_field]) + self.pred_length * (not is_train),
        )

        return data


class CountTrailingZeros(SimpleTransformation):
    """
    Add the number of 'trailing' zeros in each univariate time series as a
    feature, to be used when dealing with sparse (intermittent) time series.

    For example, for 1-d a time series `[0, 0, 2, 3, 0]`, the number of
    trailing zeros will be 1. If an n-dimensional array is provided, the first
    1-d array along the `axis` dimension will be checked for trailing zeros.
    For example, if axis is set to 1 for a 3-d array A, the transformation
    will return the number of trailing zeros in `A[0, :, 0]`.

    Parameters
    ----------
    new_field
        Name of the new field to be created, which will contain the number of
        trailing zeros.
    target_field
        Field with target values (array) of time series
    as_array
        if True, the returned field will be a numpy array of shape (1,)
    """

    @validated()
    def __init__(
        self,
        new_field: str = "trailing_zeros",
        target_field: str = FieldName.TARGET,
        axis: int = -1,
        as_array: bool = False,
    ) -> None:
        self.target_field = target_field
        self.new_field = new_field
        self.axis = axis
        self.as_array = as_array

    def transform(self, data: DataEntry) -> DataEntry:
        target = data[self.target_field]
        if len(target) == 0:
            return data
        while target.ndim > 1:
            slice_: List[Union[int, slice]] = [0] * target.ndim
            slice_[self.axis] = slice(None)
            target = target[slice_]
        trailing_zeros = len(target) - len(np.trim_zeros(target, "b"))
        data[self.new_field] = (
            np.array([trailing_zeros]) if self.as_array else trailing_zeros
        )
        return data
