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

import tempfile
import tarfile
from pathlib import Path
from typing import Optional

import pandas as pd
import pytest
from pandas.tseries import offsets

from gluonts.util import (
    copy_with,
    fixed_offset_to_timedelta,
    freq_to_offset,
    will_extractall_into,
)


def test_copy_with():
    class X:
        def __init__(self, value):
            self.value = value

    a = X(42)
    b = copy_with(a, value=99)

    assert a.value == 42
    assert b.value == 99


@pytest.mark.parametrize(
    "arcname, expect_failure",
    [
        (None, False),
        ("./file.txt", False),
        ("/a/../file.txt", False),
        ("/a/../../file.txt", True),
        ("../file.txt", True),
    ],
)
def test_will_extractall_into(arcname: Optional[str], expect_failure: bool):
    with tempfile.TemporaryDirectory() as tempdir:
        file_path = Path(tempdir) / "a" / "file.txt"
        file_path.parent.mkdir(parents=True)
        file_path.touch()

        with tarfile.open(Path(tempdir) / "archive.tar.gz", "w:gz") as tar:
            tar.add(file_path, arcname=arcname)

        if expect_failure:
            with pytest.raises(PermissionError):
                with tarfile.open(
                    Path(tempdir) / "archive.tar.gz", "r:gz"
                ) as tar:
                    will_extractall_into(tar, Path(tempdir) / "b")
        else:
            with tarfile.open(Path(tempdir) / "archive.tar.gz", "r:gz") as tar:
                will_extractall_into(tar, Path(tempdir) / "b")


@pytest.mark.parametrize("link_type", [tarfile.SYMTYPE, tarfile.LNKTYPE])
@pytest.mark.parametrize("linkname", ["/etc/passwd", "target.txt"])
def test_will_extractall_into_rejects_links(link_type, linkname):
    # Links are rejected regardless of where their target points, since
    # GluonTS archives never legitimately contain them.
    with tempfile.TemporaryDirectory() as tempdir:
        dest = Path(tempdir) / "b"
        archive_path = Path(tempdir) / "archive.tar.gz"

        with tarfile.open(archive_path, "w:gz") as tar:
            link = tarfile.TarInfo("link")
            link.type = link_type
            link.linkname = linkname
            tar.addfile(link)

        with tarfile.open(archive_path, "r:gz") as tar:
            with pytest.raises(PermissionError):
                will_extractall_into(tar, dest)


@pytest.mark.parametrize(
    "freq, expected",
    [
        # period and offset aliases
        ("M", offsets.MonthEnd()),
        ("ME", offsets.MonthEnd()),
        ("3M", offsets.MonthEnd(3)),
        ("Q", offsets.QuarterEnd(startingMonth=12)),
        ("QE", offsets.QuarterEnd(startingMonth=12)),
        ("Y", offsets.YearEnd()),
        ("YE", offsets.YearEnd()),
        ("MS", offsets.MonthBegin()),
        ("W", offsets.Week(weekday=6)),
        ("h", offsets.Hour()),
        ("30min", offsets.Minute(30)),
        # legacy aliases removed in pandas 3
        ("H", offsets.Hour()),
        ("1H", offsets.Hour()),
        ("30T", offsets.Minute(30)),
        ("S", offsets.Second()),
        ("A", offsets.YearEnd()),
        ("A-DEC", offsets.YearEnd()),
        ("AS", offsets.YearBegin()),
        ("1.5H", offsets.Minute(90)),
        ("BH", offsets.BusinessHour()),
        ("BM", offsets.BusinessMonthEnd()),
        ("2BM", offsets.BusinessMonthEnd(2)),
        ("SM", offsets.SemiMonthEnd()),
        ("BQ", offsets.BQuarterEnd(startingMonth=12)),
        ("BA", offsets.BYearEnd()),
        ("BA-JUN", offsets.BYearEnd(month=6)),
        ("BY", offsets.BYearEnd()),
        ("BAS", offsets.BYearBegin()),
        # offsets are passed through
        (offsets.Hour(2), offsets.Hour(2)),
    ],
)
def test_freq_to_offset(freq, expected):
    assert freq_to_offset(freq) == expected


def test_freq_to_offset_invalid():
    with pytest.raises(ValueError):
        freq_to_offset("not-a-freq")


@pytest.mark.parametrize(
    "freq, duration",
    [
        ("D", pd.Timedelta(days=1)),
        ("2D", pd.Timedelta(days=2)),
        ("2h", pd.Timedelta(hours=2)),
        ("15min", pd.Timedelta(minutes=15)),
    ],
)
def test_fixed_offset_to_timedelta(freq, duration):
    assert fixed_offset_to_timedelta(freq_to_offset(freq)) == duration


@pytest.mark.parametrize("freq", ["W", "MS", "B"])
def test_fixed_offset_rejects_calendar_offsets(freq):
    with pytest.raises((ValueError, TypeError)):
        fixed_offset_to_timedelta(freq_to_offset(freq))
