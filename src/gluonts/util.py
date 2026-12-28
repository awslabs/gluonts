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

import copy
import re
import sys
import tarfile
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, Union

import numpy as np
from pandas import Timedelta
from pandas.tseries.frequencies import to_offset
from pandas.tseries.offsets import BaseOffset, Day

T = TypeVar("T")


def copy_with(obj: T, **kwargs) -> T:
    """Return copy of `obj` and update attributes of the copy using `kwargs`.

    ::

        @dataclass
        class MyClass:
            value: int

        a = MyClass(1)
        b = copy_with(a, value=2)

        assert a.value == 1
        assert b.value == 2

    """

    new_obj = copy.copy(obj)

    for name, value in kwargs.items():
        setattr(new_obj, name, value)

    return new_obj


if TYPE_CHECKING:
    lazy_property = property

else:

    def lazy_property(method):
        """
        Property that is lazily evaluated.

        This is the same as::

            @property
            @lru_cache(1)
            def my_property(self):
                ...

        In addition to be more concise, `lazy_property` also works with mypy,
        since it poses to be just `property` when type checked.

        This implementation follows the recipe from the `functools`
        documentation, and mimics `functools.cached_property` which was
        introduced in Python 3.8.
        """
        return property(lru_cache(1)(method))


# Aliases removed in pandas 3, which can still appear in stored data, e.g. in
# the metadata of previously downloaded datasets.
_LEGACY_ALIASES = {
    "H": "h",
    "T": "min",
    "S": "s",
    "L": "ms",
    "U": "us",
    "N": "ns",
    "BH": "bh",
    "CBH": "cbh",
    "A": "Y",
    "AS": "YS",
    "BA": "BYE",
    "BY": "BYE",
    "BAS": "BYS",
    "BM": "BME",
    "CBM": "CBME",
    "SM": "SME",
    "BQ": "BQE",
}
_FREQ_PATTERN = re.compile(r"^(\d*\.?\d*)([A-Za-z]+)(-[A-Za-z]+)?$")


def _to_offset(freq: str) -> BaseOffset:
    try:
        return to_offset(freq, is_period=True)
    except ValueError:
        return to_offset(freq)


def freq_to_offset(freq: Union[str, BaseOffset]) -> BaseOffset:
    """Convert a frequency to a pandas offset.

    Accepts both period aliases (e.g. ``"M"``, ``"Q"``, ``"Y"``), which is
    what GluonTS uses for ``pd.Period``, and offset aliases (e.g. ``"ME"``,
    ``"QE"``, ``"YE"``). pandas >= 3 rejects period aliases in ``to_offset``.

    Legacy aliases removed in pandas 3 (e.g. ``"H"``, ``"T"``, ``"A"``) are
    mapped to their current equivalents, so that existing dataset metadata
    keeps working.

    >>> freq_to_offset("M") == freq_to_offset("ME")
    True
    >>> freq_to_offset("1H") == freq_to_offset("h")
    True
    """
    if isinstance(freq, BaseOffset):
        return freq
    try:
        return _to_offset(freq)
    except ValueError:
        match = _FREQ_PATTERN.match(freq)
        if match is None or match[2] not in _LEGACY_ALIASES:
            raise
        n, alias, suffix = match.groups()
        return _to_offset(f"{n}{_LEGACY_ALIASES[alias]}{suffix or ''}")


def fixed_offset_to_timedelta(offset: BaseOffset) -> Timedelta:
    """Convert a fixed-duration offset, including Day on pandas 3."""
    # Day is no longer a Tick in pandas 3, but these callers use fixed
    # elapsed durations rather than calendar-day arithmetic.
    if isinstance(offset, Day):
        return Timedelta(days=offset.n)
    return Timedelta(offset)


def pad_axis(
    a: np.ndarray, *, axis: int = 0, left: int = 0, right: int = 0, value=0
) -> np.ndarray:
    """Similar to ``np.pad``, but pads only a single axis using `left` and
    `right` parameters.
    ::
        >>> pad_axis([1, 2, 3, 4], left=2, right=3)
        array([0, 0, 1, 2, 3, 4, 0, 0, 0])
    """
    a = np.array(a)

    pad_width = [(0, 0)] * a.ndim
    pad_width[axis] = (left, right)
    return np.pad(a, pad_width, constant_values=value)


def will_extractall_into(tar: tarfile.TarFile, path: Path) -> None:
    """
    Check that the content of ``tar`` will be extracted within ``path`` upon
    calling ``extractall``.

    Raise a ``PermissionError`` if not.
    """
    path = Path(path).resolve()

    for member in tar.getmembers():
        member_path = (path / member.name).resolve()

        try:
            member_path.relative_to(path)
        except ValueError:
            raise PermissionError(f"'{member.name}' extracts out of target.")

        # GluonTS archives never legitimately contain links; a symlink or
        # hardlink can redirect a later member's write outside the target,
        # so reject them outright.
        if member.issym() or member.islnk():
            raise PermissionError(f"'{member.name}' is a link.")


def safe_extractall(
    tar: tarfile.TarFile,
    path: Path = Path("."),
    members=None,
    *,
    numeric_owner=False,
):
    """
    Safe wrapper around ``TarFile.extractall`` that checks all destination
    files to be strictly within the given ``path``.
    """
    will_extractall_into(tar, path)

    # Defense in depth: the ``data`` filter (Python 3.12+) also blocks
    # unsafe members.
    if sys.version_info >= (3, 12):
        tar.extractall(
            path, members, numeric_owner=numeric_owner, filter="data"
        )
    else:
        tar.extractall(path, members, numeric_owner=numeric_owner)
