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

import json
import re
import threading
from collections import Counter
import os
import sys
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import pytest

from gluonts.core.component import equals, equals_list
from gluonts.core import serde
from gluonts.core.serde import _base
from gluonts.core.serde._base import MAX_DECODE_DEPTH, Kind
from gluonts.model.predictor import Predictor
from gluonts.model.seasonal_naive import SeasonalNaivePredictor
from gluonts.time_feature import hour_of_day

# test classes are user-defined components
serde.allow_decode_namespace(__name__)


class Span(NamedTuple):
    path: Path
    line: int


class BestEpochInfo(NamedTuple):
    params_path: Path
    epoch_no: int
    metric_value: float


# Example Instances
# -----------------

best_epoch_info = BestEpochInfo(
    params_path=Path("foo/bar"), epoch_no=1, metric_value=0.5
)


numpy_array = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)

list_container = [
    best_epoch_info,
    42,
    0.7,
    "fx",
    numpy_array,
]

set_container = {best_epoch_info, 42, 0.7, "fx"}

dict_container = dict(best_epoch_info=best_epoch_info)

simple_types = [
    1,
    42.0,
    "Oh, Romeo",
    np.int32(33),
    np.float64(3.1415),
]  # float('nan')

complex_types = [
    Path("foo/bar"),
    best_epoch_info,
    numpy_array,
]

container_types = [list_container, dict_container, set_container]

examples = simple_types + complex_types + container_types  # type: ignore


def check_equality(expected, actual) -> bool:
    if isinstance(expected, set):
        # Sets are serialized as lists — we check if they have the same elements
        return equals_list(
            sorted(expected, key=hash), sorted(actual, key=hash)
        )
    elif np.issubdtype(type(expected), np.integer):
        # Integer types are expected to be equal exactly
        return np.equal(expected, actual)
    elif np.issubdtype(type(expected), np.inexact):
        # Floating point types are expected to be equal up a certain digit, as specified in np.isclose
        return np.allclose(expected, actual)
    else:
        return equals(expected, actual)


@pytest.mark.parametrize("e", examples)
def test_json_serialization(e) -> None:
    expected, actual = e, serde.load_json(serde.dump_json(e))
    assert check_equality(expected, actual)


def test_timestamp_encode_decode() -> None:
    now = pd.Timestamp.now()
    assert now == serde.decode(serde.encode(now))


def test_string_escape() -> None:
    assert serde.load_json(serde.dump_json(r"a\b")) == r"a\b"


def test_serde_fq():
    from gluonts.time_feature import hour_of_day

    assert serde.decode(serde.encode(hour_of_day)) is hour_of_day

    # functions outside of GluonTS are not decoded, even if re-exported by it
    for name in ["_operator.add", "gluonts.itertools.pickle.loads"]:
        with pytest.raises(ValueError):
            serde.decode({"__kind__": "type", "class": name})

    def foo():
        pass

    with pytest.raises(Exception):
        serde.encode(foo)


def test_serde_partial():
    make_tuple = partial(tuple, [1, 2])

    make_tuple_ = serde.decode(serde.encode(make_tuple))

    assert make_tuple_() == (1, 2)


class X(serde.Stateless):
    def m(self):
        return 42


def test_serde_method():
    x = X()

    m = serde.decode(serde.encode(x.m))

    assert m() == 42


def test_np_str_dtype():
    a = np.array(["foo"])
    serde.decode(serde.encode(a.dtype)) == a.dtype


def test_serde_init_passed_kwargs():
    # classes encoded via `__init_passed_kwargs__` (e.g. zebras periods) must
    # round-trip through the allowlist
    from gluonts import zebras as zb

    for obj in [
        zb.period("2021-01-01", "D"),
        zb.periods("2021-01-01", "D", 10),
    ]:
        assert serde.decode(serde.encode(obj)) == obj


def test_serde_dataclass_instance():
    # dataclasses that set `__init_passed_kwargs__` on the instance (not the
    # class), such as `transform.Chain`, must round-trip through the allowlist
    from gluonts.transform import Chain, Identity

    chain = Chain([Identity(), Identity()])
    assert serde.decode(serde.encode(chain)) == chain


DISALLOWED_NAMES = ["eval", "exec", "compile", "open", "input"]

# the disallowed builtins, re-exported by a module that is allowed for decoding
(
    reexported_eval,
    reexported_exec,
    reexported_compile,
    reexported_open,
    reexported_input,
) = (eval, exec, compile, open, input)


@pytest.mark.parametrize(
    "class_name",
    [f"builtins.{name}" for name in DISALLOWED_NAMES] + DISALLOWED_NAMES,
)
@pytest.mark.parametrize("kind", ["type", "instance", "stateful"])
def test_decode_disallow(class_name, kind):
    with pytest.raises(ValueError, match="is not a serde-decodable name"):
        serde.decode({"__kind__": kind, "class": class_name})


@pytest.mark.parametrize("name", DISALLOWED_NAMES)
@pytest.mark.parametrize("kind", ["type", "instance", "stateful"])
def test_decode_disallow_reexported(name, kind):
    # the name passes the namespace check, the located object is not defined
    # in an allowed namespace
    with pytest.raises(ValueError, match="is not a serde-decodable"):
        serde.decode(
            {"__kind__": kind, "class": f"{__name__}.reexported_{name}"}
        )


# `decode` only instantiates types that `encode` is known to produce; other
# classes should be rejected rather than instantiated.
@pytest.mark.parametrize(
    "class_name",
    [
        "subprocess.run",
        "subprocess.Popen",
        "subprocess.call",
        "os.system",
        "os.popen",
        "ctypes.CDLL",
        "builtins.__import__",
        "webbrowser.open",
    ],
)
@pytest.mark.parametrize("kind", ["instance", "stateful"])
def test_decode_rejects_arbitrary_callables(class_name, kind):
    with pytest.raises(ValueError, match="is not a serde-decodable name"):
        serde.decode(
            {
                "__kind__": kind,
                "class": class_name,
                "args": [],
                "kwargs": {},
            }
        )


def test_decode_rejects_partial_with_arbitrary_callable():
    with pytest.raises(ValueError, match="is not a serde-decodable name"):
        serde.decode(serde.encode(partial(os.system, "echo unsafe")))


def test_decode_rejects_partial_factory():
    with pytest.raises(ValueError, match="is not a serde-decodable type ref"):
        serde.decode(serde.encode(partial(partial, os.system, "echo unsafe")))


def test_decode_rejects_getattr_partial():
    with pytest.raises(ValueError, match="is not a serde-decodable type ref"):
        serde.decode(
            {
                "__kind__": "instance",
                "class": "functools.partial",
                "args": [
                    {"__kind__": "type", "class": "builtins.getattr"},
                    {"__kind__": "type", "class": "os"},
                    "system",
                ],
                "kwargs": {},
            }
        )


def test_decode_rejects_callable_holding_dataclass():
    # `tuple(Map(fn, iterable))` would call `fn` during decoding
    with pytest.raises(ValueError, match="Map cannot be decoded"):
        serde.decode(
            {
                "__kind__": "instance",
                "class": "builtins.tuple",
                "args": [
                    {
                        "__kind__": "instance",
                        "class": "gluonts.itertools.Map",
                        "kwargs": {
                            "fn": {
                                "__kind__": "type",
                                "class": "builtins.len",
                            },
                            "iterable": ["ab"],
                        },
                    }
                ],
            }
        )


def test_decode_rejects_partial_without_target():
    with pytest.raises(ValueError, match="requires a target"):
        serde.decode(
            {
                "__kind__": "instance",
                "class": "functools.partial",
                "args": [],
                "kwargs": {},
            }
        )


def test_decode_rejects_excessive_depth():
    value = None
    for _ in range(MAX_DECODE_DEPTH + 1):
        value = [value]

    with pytest.raises(ValueError, match="Maximum serde decoding depth"):
        serde.decode(value)


def test_decode_rejects_unknown_class_in_predictor(tmp_path):
    # End-to-end: a predictor.json referencing a class `encode` never produces
    # is rejected when loaded through the deserialize API.
    canary = tmp_path / "canary"
    (tmp_path / "gluonts-config.json").write_text(
        serde.dump_json(
            {
                "type": "gluonts.model.predictor.RepresentablePredictor",
                "version": "test",
            }
        )
    )
    (tmp_path / "predictor.json").write_text(
        serde.dump_json(
            {
                "__kind__": "instance",
                "class": "subprocess.run",
                "args": [["/bin/sh", "-c", f"touch {canary}"]],
                "kwargs": {},
            }
        )
    )

    with pytest.raises(ValueError, match="is not a serde-decodable name"):
        Predictor.deserialize(tmp_path)

    assert not canary.exists()


# Negative tests for the decode allowlist. They only use harmless targets: if a
# check regresses, the test fails without running anything.


def type_ref(class_name):
    return {"__kind__": "type", "class": class_name}


def instance(class_name, args=(), kwargs=None, kind="instance"):
    return {
        "__kind__": kind,
        "class": class_name,
        "args": list(args),
        "kwargs": kwargs or {},
    }


@pytest.fixture
def default_namespaces(monkeypatch):
    # only the default namespaces, without the registrations of test modules
    monkeypatch.setattr(_base, "_decode_registered_namespaces", Counter())
    monkeypatch.delenv(_base._DECODE_NAMESPACES_ENV, raising=False)


class Component(serde.Stateless):
    property_reads = 0
    iterations = 0
    value = 1

    def __init__(self, n: int = 1) -> None:
        self.n = n

    def __iter__(self):
        Component.iterations += 1
        return iter(range(self.n))

    @property
    def prop(self):
        Component.property_reads += 1
        return self.n

    @staticmethod
    def static():
        return 0

    @classmethod
    def cls_method(cls):
        return 42

    def method(self):
        return self.n


class State(serde.Stateful):
    def __init__(self, n: int = 1) -> None:
        self.n = n


@pytest.fixture
def counters():
    Component.property_reads = 0
    Component.iterations = 0
    yield
    assert Component.property_reads == 0
    assert Component.iterations == 0


@pytest.mark.parametrize(
    "class_name",
    [
        "gluonts.itertools.Map",
        "gluonts.itertools.StarMap",
        "gluonts.itertools.Filter",
        "gluonts.itertools.Cached",
        "gluonts.itertools.PickleCached",
        "gluonts.dataset.artificial.recipe.Eval",
        "gluonts.shell.env.TrainEnv",
        "gluonts.shell.util.invoke_with",
    ],
)
@pytest.mark.parametrize("kind", ["type", "instance", "stateful"])
def test_decode_rejects_denied_classes(class_name, kind):
    with pytest.raises(ValueError, match="cannot be decoded"):
        serde.decode(instance(class_name, kind=kind))


@pytest.mark.parametrize(
    "class_name",
    [
        "gluonts.dataset.common.Map",
        "gluonts.dataset.common.Cached",
        "gluonts.dataset.pandas.StarMap",
    ],
)
@pytest.mark.parametrize("kind", ["type", "instance", "stateful"])
def test_decode_rejects_reexported_denied_classes(class_name, kind):
    # denied by where the class is defined, not by the name it is loaded under
    with pytest.raises(ValueError, match="is not a serde-decodable type"):
        serde.decode(instance(class_name, kind=kind))


@pytest.mark.parametrize(
    "class_name",
    [
        "_operator.add",
        "collections.OrderedDict",
        "numpy.ndarray.tofile",
        "gluonts.nursery.daf.engine",
        "gluonts.core.serde._base.Stateless.__init__",
    ],
)
def test_decode_rejects_type_ref_names(default_namespaces, class_name):
    with pytest.raises(ValueError, match="is not a serde-decodable name"):
        serde.decode(type_ref(class_name))


@pytest.mark.parametrize(
    "class_name",
    [
        # objects re-exported by GluonTS modules
        "gluonts.model.predictor.Path",
        "gluonts.core.serde._base.locate",
        "gluonts.itertools.pickle.loads",
        "gluonts.core.serde._base.inspect",
        # numpy names that are not scalar types
        "numpy.ndarray",
        "numpy.asarray",
    ],
)
def test_decode_rejects_type_refs(default_namespaces, class_name):
    with pytest.raises(ValueError, match="is not a serde-decodable type ref"):
        serde.decode(type_ref(class_name))


def test_decode_checks_names_before_import(default_namespaces):
    if "tabnanny" in sys.modules:
        pytest.skip("tabnanny is already imported")

    for kind in ["type", "instance", "stateful"]:
        with pytest.raises(ValueError, match="is not a serde-decodable name"):
            serde.decode(instance("tabnanny.check", kind=kind))

    assert "tabnanny" not in sys.modules


def test_getattr_decodes_methods():
    assert serde.decode(serde.encode(Component(n=3).method))() == 3
    assert serde.decode(serde.encode(Component().cls_method))() == 42
    assert serde.decode(serde.encode(Component.cls_method))() == 42


@pytest.mark.parametrize(
    "args, kwargs",
    [
        # dunders
        ([serde.encode(Component()), "__class__"], {}),
        ([serde.encode(Component()), "__init__"], {}),
        ([serde.encode(Component()), "__reduce_ex__"], {}),
        ([type_ref(f"{__name__}.Component"), "__subclasses__"], {}),
        # anything but `getattr(obj, name)`
        ([serde.encode(Component())], {}),
        ([serde.encode(Component()), "method", None], {}),
        ([serde.encode(Component()), 1], {}),
        ([serde.encode(Component())], {"name": "method"}),
        ([], {}),
    ],
)
def test_getattr_rejects_wrong_arguments(counters, args, kwargs):
    with pytest.raises(
        ValueError, match="getattr can only be used to decode bound methods"
    ):
        serde.decode(instance("builtins.getattr", args, kwargs))


@pytest.mark.parametrize(
    "obj, name",
    [
        (serde.encode(Component()), "prop"),
        (serde.encode(Component()), "n"),
        (serde.encode(Component()), "value"),
        (serde.encode(Component()), "static"),
        (serde.encode(Component()), "missing"),
        (type_ref(f"{__name__}.Component"), "prop"),
        (type_ref(f"{__name__}.Component"), "method"),
        (type_ref("gluonts.time_feature.hour_of_day"), "func"),
        # a function stored on an instance is not bound to it
        (
            instance(
                f"{__name__}.State",
                kwargs={"fn": type_ref("gluonts.time_feature.hour_of_day")},
                kind="stateful",
            ),
            "fn",
        ),
    ],
)
def test_getattr_rejects_non_methods(counters, obj, name):
    with pytest.raises(
        ValueError, match="is not a method and cannot be decoded"
    ):
        serde.decode(instance("builtins.getattr", [obj, name]))


@pytest.mark.parametrize(
    "class_name",
    [
        "builtins.tuple",
        "builtins.list",
        "builtins.set",
        "builtins.frozenset",
        "builtins.dict",
    ],
)
@pytest.mark.parametrize(
    "args, kwargs",
    [
        ([serde.encode(Component(n=2))], {}),
        ([serde.encode((1, 2))], {}),
        (["ab"], {}),
        ([[1], [2]], {}),
        ([], {"a": 1}),
    ],
)
def test_containers_are_only_decoded_from_lists(
    counters, class_name, args, kwargs
):
    with pytest.raises(
        ValueError, match="can only be decoded from a plain list"
    ):
        serde.decode(instance(class_name, args, kwargs))


@pytest.mark.parametrize(
    "class_name",
    ["builtins.tuple", "builtins.list", "builtins.set", "builtins.frozenset"],
)
def test_containers_are_not_decoded_from_dicts(class_name):
    with pytest.raises(
        ValueError, match="can only be decoded from a plain list"
    ):
        serde.decode(instance(class_name, [{"a": 1}]))


def test_containers_decode_from_plain_lists():
    assert serde.decode(instance("builtins.tuple", [[1, 2]])) == (1, 2)
    assert serde.decode(instance("builtins.frozenset", [[1]])) == {1}
    assert serde.decode(instance("builtins.dict", [[["a", 1]]])) == {"a": 1}
    assert serde.decode(instance("builtins.dict", [{"a": 1}])) == {"a": 1}


def test_stateful_roundtrip():
    assert serde.decode(serde.encode(State(n=3))).n == 3


@pytest.mark.parametrize(
    "class_name",
    [
        f"{__name__}.Component",
        f"{__name__}.BestEpochInfo",
        "gluonts.model.seasonal_naive.SeasonalNaivePredictor",
        "builtins.dict",
        "builtins.tuple",
        "builtins.getattr",
        "functools.partial",
        # the base class itself
        "gluonts.core.serde.Stateful",
        "gluonts.core.serde._base.Stateful",
    ],
)
def test_stateful_kind_requires_stateful_subclass(class_name):
    with pytest.raises(ValueError, match="is not a serde.Stateful type"):
        serde.decode(instance(class_name, kwargs={"n": 1}, kind="stateful"))


def write_model(path, type_name, payload=None, legacy=False):
    if legacy:
        (path / "type.txt").write_text(type_name)
    else:
        (path / "gluonts-config.json").write_text(
            json.dumps({"type": type_name, "version": "test"})
        )
    (path / "predictor.json").write_text(serde.dump_json(payload))


SEASONAL_NAIVE = "gluonts.model.seasonal_naive.SeasonalNaivePredictor"


@pytest.mark.parametrize("legacy", [False, True])
def test_predictor_roundtrip(tmp_path, legacy):
    predictor = SeasonalNaivePredictor(prediction_length=3, season_length=2)
    write_model(tmp_path, SEASONAL_NAIVE, predictor, legacy=legacy)
    assert Predictor.deserialize(tmp_path) == predictor


@pytest.mark.parametrize("type_name", [42, None, ["x"], {"a": "b"}])
def test_predictor_deserialize_rejects_invalid_type(tmp_path, type_name):
    write_model(tmp_path, type_name)
    with pytest.raises(ValueError, match="Invalid predictor type"):
        Predictor.deserialize(tmp_path)


@pytest.mark.parametrize(
    "type_name, match",
    [
        ("collections.OrderedDict", "is not a serde-decodable name"),
        ("builtins.eval", "is not a serde-decodable name"),
        (f"{SEASONAL_NAIVE}.__init__", "is not a serde-decodable name"),
        ("gluonts.shell.env.TrainEnv", "cannot be decoded"),
        # located, but not a GluonTS type
        ("numpy.ndarray", "is not a serde-decodable type"),
        ("numpy.asarray", "is not a serde-decodable type"),
        ("gluonts.model.predictor.Path", "is not a serde-decodable type"),
        ("gluonts.dataset.common.Map", "is not a serde-decodable type"),
        ("gluonts.time_feature.hour_of_day", "is not a serde-decodable type"),
    ],
)
@pytest.mark.parametrize("legacy", [False, True])
def test_predictor_deserialize_rejects_type(
    tmp_path, type_name, match, legacy
):
    write_model(tmp_path, type_name, legacy=legacy)
    with pytest.raises(ValueError, match=match):
        Predictor.deserialize(tmp_path)


def test_predictor_deserialize_checks_type_before_import(tmp_path):
    if "tabnanny" in sys.modules:
        pytest.skip("tabnanny is already imported")

    write_model(tmp_path, "tabnanny.check")
    with pytest.raises(ValueError, match="is not a serde-decodable name"):
        Predictor.deserialize(tmp_path)
    assert "tabnanny" not in sys.modules


@pytest.mark.parametrize(
    "payload",
    [
        None,
        [1, 2],
        {"prediction_length": 3},
        (0,),
        Component(),
        # a different predictor than the one named in the config
        partial(SeasonalNaivePredictor, prediction_length=3, season_length=2),
    ],
)
def test_representable_predictor_rejects_other_payloads(tmp_path, payload):
    write_model(tmp_path, SEASONAL_NAIVE, payload)
    with pytest.raises(ValueError, match="does not contain a"):
        Predictor.deserialize(tmp_path)


def test_representable_predictor_rejects_other_predictor(tmp_path):
    from gluonts.model.trivial.constant import ConstantValuePredictor

    payload = ConstantValuePredictor(prediction_length=3, value=0.0)
    write_model(tmp_path, SEASONAL_NAIVE, payload)
    with pytest.raises(ValueError, match="does not contain a"):
        Predictor.deserialize(tmp_path)


def test_allow_decode_namespace(default_namespaces):
    encoded = serde.encode(Component(n=3))
    with pytest.raises(ValueError, match="allow_decode_namespace"):
        serde.decode(encoded)

    with serde.allow_decode_namespace(__name__):
        assert serde.decode(encoded).n == 3

    # the registration is removed on exit
    with pytest.raises(ValueError, match="is not a serde-decodable name"):
        serde.decode(encoded)

    # default namespaces stay allowed
    with serde.allow_decode_namespace("gluonts"):
        pass
    assert "gluonts" in _base._current_namespaces()


def test_allow_decode_namespace_is_counted(default_namespaces):
    encoded = serde.encode(Component(n=3))

    # nested (or concurrent) registrations of the same name
    with serde.allow_decode_namespace(__name__):
        with serde.allow_decode_namespace(__name__):
            pass
        # the inner exit does not remove the outer registration
        assert serde.decode(encoded).n == 3
    with pytest.raises(ValueError, match="is not a serde-decodable name"):
        serde.decode(encoded)

    # without `with`, the registration is permanent
    serde.allow_decode_namespace(__name__)
    assert serde.decode(encoded).n == 3


def test_allow_decode_namespace_concurrent(default_namespaces):
    encoded = serde.encode(Component(n=3))
    entered = threading.Barrier(2)
    other_exited = threading.Event()

    def other():
        with serde.allow_decode_namespace(__name__):
            entered.wait()
        other_exited.set()

    thread = threading.Thread(target=other)
    with serde.allow_decode_namespace(__name__):
        thread.start()
        entered.wait()
        other_exited.wait()
        assert serde.decode(encoded).n == 3
    thread.join()


def test_rejection_names_namespace_to_allow(default_namespaces):
    encoded = serde.encode(Component(n=3))
    with pytest.raises(
        ValueError,
        match=re.escape(f"allow_decode_namespace({__name__.split('.')[0]!r})"),
    ):
        serde.decode(encoded)

    with pytest.raises(
        ValueError,
        match=re.escape("allow_decode_namespace('gluonts.nursery.daf')"),
    ):
        serde.decode(type_ref("gluonts.nursery.daf.engine.Trainer"))

    # no suggestion to allow the standard library
    with pytest.raises(ValueError) as excinfo:
        serde.decode(type_ref("os.system"))
    assert "allow_decode_namespace(" not in str(excinfo.value)


def test_namespaces_are_read_once_per_decode(default_namespaces, monkeypatch):
    reads = []
    getenv = os.environ.get

    def tracking_get(key, *args):
        if key == _base._DECODE_NAMESPACES_ENV:
            reads.append(key)
        return getenv(key, *args)

    monkeypatch.setattr(_base.os.environ, "get", tracking_get)
    serde.decode(serde.encode([hour_of_day] * 10))
    assert len(reads) == 1


def test_decode_namespaces_env(default_namespaces, monkeypatch):
    encoded = serde.encode(Component(n=3))
    with pytest.raises(ValueError, match="is not a serde-decodable name"):
        serde.decode(encoded)

    monkeypatch.setenv(_base._DECODE_NAMESPACES_ENV, f" other, {__name__} ")
    assert serde.decode(encoded).n == 3


@pytest.mark.parametrize(
    "name",
    ["", ".", "a..b", "a.", ".a", "pkg.__init__", "__builtins__", None, 42],
)
def test_allow_decode_namespace_rejects_invalid_names(
    default_namespaces, name
):
    with pytest.raises(ValueError, match="Invalid namespace"):
        serde.allow_decode_namespace(name)


@pytest.mark.parametrize(
    "name",
    [
        "os",
        "os.path",
        "builtins",
        "subprocess",
        "importlib",
        "pickle",
        "gluonts.shell",
        "gluonts.shell.env",
        "gluonts.itertools.Map",
        "gluonts.dataset.artificial.recipe.Eval",
    ],
)
def test_allow_decode_namespace_rejects_denied_names(default_namespaces, name):
    with pytest.raises(ValueError, match="cannot be allowed for decoding"):
        serde.allow_decode_namespace(name)
    assert name not in _base._decode_registered_namespaces


@pytest.mark.parametrize(
    "value, match",
    [
        ("os", "cannot be allowed for decoding"),
        ("gluonts.shell", "cannot be allowed for decoding"),
        ("a..b", "Invalid namespace"),
    ],
)
def test_decode_namespaces_env_rejects_invalid_names(
    default_namespaces, monkeypatch, value, match
):
    monkeypatch.setenv(_base._DECODE_NAMESPACES_ENV, value)
    with pytest.raises(ValueError, match=match):
        serde.decode(type_ref("gluonts.time_feature.hour_of_day"))


def _check(name):
    _base._check_name(name, Kind.Instance, _base._current_namespaces())


def test_nursery_requires_registration(default_namespaces):
    name = "gluonts.nursery.autogluon_tabular.predictor.TabularPredictor"
    other = "gluonts.nursery.daf.engine.Trainer"

    for class_name in [name, other]:
        with pytest.raises(ValueError, match="is not a serde-decodable name"):
            _check(class_name)

    with serde.allow_decode_namespace("gluonts.nursery.autogluon_tabular"):
        _check(name)
        # registering one nursery module does not allow the others
        with pytest.raises(ValueError, match="is not a serde-decodable name"):
            _check(other)
