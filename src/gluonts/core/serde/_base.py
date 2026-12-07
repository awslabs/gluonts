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

import inspect
import os
import sys
import textwrap
import threading
from collections import Counter
from enum import Enum
from functools import singledispatch, partial
from pathlib import PurePath
from pydoc import locate
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    NamedTuple,
    Optional,
    Tuple,
    cast,
)

import numpy as np
import toolz
from toolz.dicttoolz import valmap

from gluonts.core import fqname_for
from gluonts.pydantic import BaseModel

bad_type_msg = textwrap.dedent("""
    Cannot serialize type {}. See the documentation of the `encode` and
    `validate` functions at

        http://gluon-ts.mxnet.io/api/gluonts/gluonts.html

    and the Python documentation of the `__getnewargs_ex__` magic method at

        https://docs.python.org/3/library/pickle.html#object.__getnewargs_ex__

    for more information how to make this type serializable.
    """).lstrip()


class StatelessMeta(type):
    def __call__(cls, *args, **kwargs):
        self = cls.__new__(cls, *args, **kwargs)
        if isinstance(self, cls):
            self.__init__(*args, **kwargs)
            self.__init_args__ = args, kwargs
            self.__sealed__ = True
        return self


class Stateless(metaclass=StatelessMeta):
    def __getnewargs_ex__(self):
        return self.__init_args__

    def __setattr__(self, name, value):
        if hasattr(self, "__sealed__"):
            classname = self.__class__.__name__
            raise ValueError(
                f"Assignment to `{name}` outside of `{classname}.__init__`."
            )
        return object.__setattr__(self, name, value)


class Stateful:
    pass


class Kind(str, Enum):
    Type = "type"
    Instance = "instance"
    Stateful = "stateful"


@singledispatch
def encode(v: Any) -> Any:
    """
    Transforms a value `v` as a serializable intermediate representation (for
    example, named tuples are encoded as dictionaries). The intermediate
    representation is then recursively traversed and serialized either as
    Python code or as JSON string.

    This function is decorated with :func:`~functools.singledispatch` and can
    be specialized by clients for families of types that are not supported by
    the basic implementation (explained below).

    Examples
    --------

    The conversion logic implemented by the basic implementation is used
    as a fallback and is best explained by a series of examples.

    Lists (as lists).

    >>> encode([1, 2.0, '3'])
    [1, 2.0, '3']

    Dictionaries (as dictionaries).

    >>> encode({'a': 1, 'b': 2.0, 'c': '3'})
    {'a': 1, 'b': 2.0, 'c': '3'}

    Named tuples (as dictionaries with a
    ``'__kind__': <Kind.Instance: 'instance'>`` member).

    >>> from pprint import pprint
    >>> from typing import NamedTuple
    >>> class ComplexNumber(NamedTuple):
    ...     x: float = 0.0
    ...     y: float = 0.0
    >>> pprint(encode(ComplexNumber(4.0, 2.0)))
    {'__kind__': <Kind.Instance: 'instance'>,
     'class': 'gluonts.core.serde._base.ComplexNumber',
     'kwargs': {'x': 4.0, 'y': 2.0}}

    Classes with a :func:`~gluonts.core.component.validated` initializer (as
    dictionaries with a ``'__kind__': <Kind.Instance: 'instance'>`` member).

    >>> from gluonts.core.component import validated
    >>> class ComplexNumber:
    ...     @validated()
    ...     def __init__(self, x: float = 0.0, y: float = 0.0) -> None:
    ...         self.x = x
    ...         self.y = y
    >>> pprint(encode(ComplexNumber(4.0, 2.0)))
    {'__kind__': <Kind.Instance: 'instance'>,
     'args': [],
     'class': 'gluonts.core.serde._base.ComplexNumber',
     'kwargs': {'x': 4.0, 'y': 2.0}}

    Classes with a ``__getnewargs_ex__`` magic method (as dictionaries with a
    ``'__kind__': <Kind.Instance: 'instance'>`` member).

    >>> from gluonts.core.component import validated
    >>> class ComplexNumber:
    ...     def __init__(self, x: float = 0.0, y: float = 0.0) -> None:
    ...         self.x = x
    ...         self.y = y
    ...     def __getnewargs_ex__(self):
    ...         return [], {'x': self.x, 'y': self.y}
    >>> pprint(encode(ComplexNumber(4.0, 2.0)))
    {'__kind__': <Kind.Instance: 'instance'>,
     'args': [],
     'class': 'gluonts.core.serde._base.ComplexNumber',
     'kwargs': {'x': 4.0, 'y': 2.0}}


    Types (as dictionaries with a ``'__kind__': <Kind.Type: 'type'> member``).

    >>> encode(ComplexNumber)
    {'__kind__': <Kind.Type: 'type'>,
     'class': 'gluonts.core.serde._base.ComplexNumber'}

    Parameters
    ----------
    v
        The value to be encoded.

    Returns
    -------
    Any
        An encoding of ``v`` that can be serialized to Python code or
        JSON string.

    See Also
    --------
    decode
        Inverse function.
    dump_json
        Serializes an object to a JSON string.
    """
    if v is None:
        return None

    if isinstance(v, (float, int, str)):
        return v

    # check for namedtuples first, to encode them not as plain tuples
    if isinstance(v, tuple) and hasattr(v, "_asdict"):
        v = cast(NamedTuple, v)
        return {
            "__kind__": Kind.Instance,
            "class": fqname_for(v.__class__),
            "kwargs": encode(v._asdict()),
        }

    if isinstance(v, (tuple, set)):
        return {
            "__kind__": Kind.Instance,
            "class": fqname_for(type(v)),
            "args": [list(map(encode, v))],
        }

    if isinstance(v, list):
        return list(map(encode, v))

    if isinstance(v, dict):
        return valmap(encode, v)

    if isinstance(v, type):
        return {"__kind__": Kind.Type, "class": fqname_for(v)}

    if hasattr(v, "__init_passed_kwargs__"):
        return {
            "__kind__": Kind.Instance,
            "class": fqname_for(v.__class__),
            "kwargs": encode(v.__init_passed_kwargs__),  # mypy: ignore
        }

    if hasattr(v, "__getnewargs_ex__"):
        args, kwargs = v.__getnewargs_ex__()  # mypy: ignore

        return {
            "__kind__": Kind.Instance,
            "class": fqname_for(v.__class__),
            # args need to be a list, since we encode tuples explicitly
            "args": encode(list(args)),
            "kwargs": encode(kwargs),
        }

    try:
        # as fallback, we try to just take the path of the value
        fqname = fqname_for(v)
        assert (
            "<lambda>" not in fqname
        ), f"Can't serialize lambda function {fqname}"

        if hasattr(v, "__self__") and hasattr(v, "__func__"):
            # v is a method
            # to model`obj.method`, we encode `getattr(obj, "method")`
            return {
                "__kind__": Kind.Instance,
                "class": fqname_for(getattr),
                "args": encode((v.__self__, v.__func__.__name__)),
            }

        return {"__kind__": Kind.Type, "class": fqname_for(v)}
    except AttributeError:
        pass

    raise RuntimeError(bad_type_msg.format(fqname_for(v.__class__)))


@encode.register(Stateful)
def encode_from_state(v: Stateful) -> Any:
    return {
        "__kind__": Kind.Stateful,
        "class": fqname_for(v.__class__),
        "kwargs": encode(v.__dict__),
    }


@encode.register(PurePath)
def encode_path(v: PurePath) -> Any:
    """
    Specializes :func:`encode` for invocations where ``v`` is an instance of
    the :class:`~PurePath` class.
    """
    return {
        "__kind__": Kind.Instance,
        "class": fqname_for(v.__class__),
        "args": [str(v)],
    }


@encode.register(BaseModel)
def encode_pydantic_model(v: BaseModel) -> Any:
    """
    Specializes :func:`encode` for invocations where ``v`` is an instance of
    the :class:`~BaseModel` class.
    """
    return {
        "__kind__": Kind.Instance,
        "class": fqname_for(v.__class__),
        "kwargs": encode(v.__dict__),
    }


@encode.register(partial)
def encode_partial(v: partial) -> Any:
    args = (v.func,) + v.args
    return {
        "__kind__": Kind.Instance,
        "class": fqname_for(v.__class__),
        "args": encode(args),
        "kwargs": encode(v.keywords),
    }


MAX_DECODE_DEPTH = 64


# What `decode` resolves
# ----------------------
# 1. Names are checked before `pydoc.locate` imports anything: a name must be
#    one of the fixed constructors below or lie in an allowed namespace.
# 2. Located classes and functions must be *defined* in an allowed namespace;
#    re-exports do not count.
# 3. `Kind.Instance` / `Kind.Stateful` only instantiate classes that opt into
#    serde; `Kind.Type` only returns classes, functions and a few fixed values.

# Constructors emitted by the registered `encode` handlers for non-GluonTS
# types (see serde/np.py, serde/pd.py, mx/serde.py, zebras/_period.py).
# Backends that add `encode.register` handlers must add their target here.
decode_allow_fqnames = frozenset(
    {
        "numpy.dtype",
        "numpy.array",
        "numpy.datetime64",
        "pandas.Timestamp",
        "pandas.Period",
        "pandas.tseries.frequencies.to_offset",
        "mxnet.nd.array",
        "mxnet.context.Context",
        "gluonts.zebras.periods",
    }
)

# Builtins that `encode` emits directly (tuples/sets, methods via `getattr`,
# `functools.partial`).
decode_allow_builtins = frozenset(
    {tuple, set, frozenset, list, dict, getattr, partial}
)
_decode_containers = (tuple, set, frozenset, list, dict)

# Non-GluonTS values allowed as `Kind.Type` (e.g. `dtype=float`,
# `agg_fun=np.nanmean`), in addition to numpy scalar types and ufuncs.
_numpy_reducers = """
    mean nanmean median nanmedian average sum nansum prod nanprod min nanmin
    amin max nanmax amax ptp std nanstd var nanvar
""".split()
decode_allow_type_refs = (
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    tuple,
    list,
    dict,
    set,
    frozenset,
    toolz.identity,
    *(getattr(np, name) for name in _numpy_reducers if hasattr(np, name)),
)

# Namespaces resolved by default. AutoGluon saves its time features in models.
_decode_default_namespaces = (
    "gluonts",
    "autogluon.timeseries.utils.datetime.time_features",
)
# Not resolved unless registered themselves (unreviewed code); a registered
# namespace wins over an opt-in prefix of the same or shorter length.
_decode_opt_in_namespaces = ("gluonts.nursery",)
# Never resolved (not even as `Kind.Type`), and cannot be allowed: these run
# processes, `eval` strings, unpickle, or call stored callables.
decode_deny = (
    "gluonts.shell",
    "gluonts.dataset.artificial.recipe.Eval",
    "gluonts.itertools.Map",
    "gluonts.itertools.StarMap",
    "gluonts.itertools.Filter",
    "gluonts.itertools.Cached",
    "gluonts.itertools.PickleCached",
)

_DECODE_NAMESPACES_ENV = "GLUONTS_DECODE_NAMESPACES"
_decode_namespaces_lock = threading.Lock()
_decode_registered_namespaces: Counter = Counter()

# package -> base classes: subclasses of these defined in the package are
# allowed as `Kind.Type`. Registered by extensions that take such classes as
# arguments, see `_allow_type_references`.
_decode_type_ref_bases: Dict[str, Tuple[type, ...]] = {}


class allow_decode_namespace:
    """
    Allow :func:`decode` to resolve classes and functions defined in module
    ``name`` (and its submodules), e.g. user-defined components. Only
    register trusted code.

    The registration is process-wide. Used as a context manager, it is removed
    again on exit (registrations are counted, so nested or concurrent uses of
    the same name are fine)::

        with serde.allow_decode_namespace("my_project"):
            predictor = Predictor.deserialize(path)

    Namespaces can also be listed, comma-separated, in the
    ``GLUONTS_DECODE_NAMESPACES`` environment variable.
    """

    def __init__(self, name: str) -> None:
        _validate_namespace(name)
        self.name = name
        with _decode_namespaces_lock:
            _decode_registered_namespaces[name] += 1

    def __enter__(self) -> "allow_decode_namespace":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        with _decode_namespaces_lock:
            _decode_registered_namespaces[self.name] -= 1
            if _decode_registered_namespaces[self.name] <= 0:
                del _decode_registered_namespaces[self.name]


def _allow_type_references(package: str, *bases: type) -> None:
    """
    Allow subclasses of ``bases`` defined in ``package`` as ``Kind.Type``; for
    extensions that take such classes as arguments.
    """
    _decode_type_ref_bases[package] = (
        _decode_type_ref_bases.get(package, ()) + bases
    )


def _matches(name: str, prefixes: Iterable[str]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def _longest_match(name: str, prefixes: Iterable[str]) -> int:
    return max(
        (len(p) for p in prefixes if _matches(name, [p])),
        default=-1,
    )


def _is_dotted_name(name: Any) -> bool:
    """Dotted identifiers without dunder parts, except a leading `__main__`."""
    if not isinstance(name, str) or not name:
        return False
    parts = name.split(".")
    return all(
        part.isidentifier()
        and (not part.startswith("__") or (i == 0 and part == "__main__"))
        for i, part in enumerate(parts)
    )


def _validate_namespace(name: Any) -> None:
    if not _is_dotted_name(name):
        raise ValueError(f"Invalid namespace {name!r}.")
    if name.split(".")[0] in sys.stdlib_module_names or _matches(
        name, decode_deny
    ):
        raise ValueError(f"Namespace {name!r} cannot be allowed for decoding.")


def _current_namespaces() -> FrozenSet[str]:
    """Snapshot of the allowed namespaces, taken once per `decode` call."""
    env = [
        name.strip()
        for name in os.environ.get(_DECODE_NAMESPACES_ENV, "").split(",")
        if name.strip()
    ]
    for name in env:
        _validate_namespace(name)
    with _decode_namespaces_lock:
        registered = set(_decode_registered_namespaces)
    return frozenset(_decode_default_namespaces) | registered | set(env)


def _in_namespaces(name: str, namespaces: FrozenSet[str]) -> bool:
    """Whether ``name`` (a module or object path) is in an allowed module."""
    if _matches(name, decode_deny):
        return False
    allowed = _longest_match(name, namespaces)
    return allowed >= 0 and allowed >= _longest_match(
        name, _decode_opt_in_namespaces
    )


def _qualified_name(obj: Any) -> Optional[str]:
    module = getattr(obj, "__module__", None)
    qualname = getattr(obj, "__qualname__", None)
    if isinstance(module, str) and isinstance(qualname, str):
        return f"{module}.{qualname}"
    return None


def _defined_in(obj: Any, namespaces: FrozenSet[str]) -> bool:
    """Whether ``obj`` is defined (not just re-exported) in ``namespaces``."""
    name = _qualified_name(obj)
    return name is not None and _in_namespaces(name, namespaces)


def _hint(name: str) -> str:
    hint = " Only load models from trusted sources."
    parts = name.split(".")
    if _matches(name, _decode_opt_in_namespaces):
        namespace = ".".join(parts[:3])
    else:
        namespace = parts[0]
    if namespace in sys.stdlib_module_names or _matches(
        namespace, decode_deny
    ):
        return hint
    return (
        hint + f" To load components from {namespace!r}, first call "
        f"`gluonts.core.serde.allow_decode_namespace({namespace!r})`."
    )


_decode_allow_builtin_names = frozenset(map(fqname_for, decode_allow_builtins))
_decode_allow_type_ref_names = frozenset(
    filter(None, map(_qualified_name, decode_allow_type_refs))
) | frozenset(map(fqname_for, decode_allow_type_refs))


def _check_name(name: Any, kind: Kind, namespaces: FrozenSet[str]) -> None:
    """Reject names that `encode` would not produce, before importing them."""
    if not isinstance(name, str) or not name:
        raise ValueError(f"Invalid class name {name!r}.")
    if not _is_dotted_name(name):
        raise ValueError(f"{name} is not a serde-decodable name.")
    if _matches(name, decode_deny):
        raise ValueError(f"{name} cannot be decoded.")

    if (
        name in decode_allow_fqnames
        or name in _decode_allow_builtin_names
        or _in_namespaces(name, namespaces)
    ):
        return
    if kind == Kind.Instance and name.split(".")[0] == "pathlib":
        return
    if kind == Kind.Type and (
        name in _decode_allow_type_ref_names
        # numpy scalar types and ufuncs, e.g. `numpy.float32`
        or (name.startswith("numpy.") and name.count(".") == 1)
        or _matches(name, _decode_type_ref_bases)
    ):
        return

    raise ValueError(f"{name} is not a serde-decodable name." + _hint(name))


def _opts_into_serde(cls: type) -> bool:
    """Whether ``cls`` declares one of the encodings `encode` supports."""
    return (
        issubclass(cls, (Stateless, Stateful, BaseModel))
        # NamedTuple
        or (issubclass(cls, tuple) and hasattr(cls, "_fields"))
        # `@validated` attaches the pydantic model to `__init__`
        or getattr(cls.__init__, "Model", None) is not None
        # `serde.dataclass` classes are pydantic dataclasses
        or hasattr(cls, "__pydantic_model__")
        or hasattr(cls, "__pydantic_fields__")
        # classes that define the encode protocol themselves
        or hasattr(cls, "__init_passed_kwargs__")
        or hasattr(cls, "__getnewargs_ex__")
    )


def _is_decode_safe(cls: Any, name: str, namespaces: FrozenSet[str]) -> bool:
    """Whether :func:`decode` may instantiate ``cls``."""
    if name in decode_allow_fqnames:
        return True
    if any(cls is allowed for allowed in decode_allow_builtins):
        return True
    if not isinstance(cls, type):
        return False
    if issubclass(cls, PurePath):
        return cls.__module__.split(".")[0] == "pathlib"
    return _defined_in(cls, namespaces) and _opts_into_serde(cls)


def _is_type_ref_safe(obj: Any, name: str, namespaces: FrozenSet[str]) -> bool:
    """Whether :func:`decode` may return ``obj`` for ``Kind.Type``."""
    if name in decode_allow_fqnames:
        return True
    if any(obj is allowed for allowed in decode_allow_type_refs):
        return True
    if isinstance(obj, np.ufunc):
        return True
    if isinstance(obj, type):
        if issubclass(obj, (np.generic, np.dtype)):
            return True
        for package, bases in _decode_type_ref_bases.items():
            if _matches(name, [package]) and issubclass(obj, bases):
                return _matches(obj.__module__, [package])
        return _defined_in(obj, namespaces)
    # plain Python functions, e.g. `gluonts.time_feature.hour_of_day`
    return inspect.isfunction(obj) and _defined_in(obj, namespaces)


def _check_partial(args: Any, namespaces: FrozenSet[str]) -> None:
    if not args:
        raise ValueError("functools.partial requires a target.")
    target = args[0]
    target_name = _qualified_name(target) or repr(target)
    if any(target is t for t in (partial, getattr)) or not _is_decode_safe(
        target, target_name, namespaces
    ):
        raise ValueError(
            f"{target_name} cannot be used as a partial target during "
            "decoding."
        )


def _check_container(cls: Any, args: Any, kwargs: Any) -> None:
    # `encode` emits `tuple([...])`; never iterate a decoded object
    allowed_arg_types = (list, dict) if cls is dict else (list,)
    if (
        kwargs
        or len(args) > 1
        or (args and type(args[0]) not in allowed_arg_types)
    ):
        raise ValueError(
            f"{fqname_for(cls)} can only be decoded from a plain list."
        )


def _decode_getattr(args: Any, kwargs: Any) -> Any:
    # `encode` emits `getattr(obj, name)` only for bound methods
    if (
        kwargs
        or len(args) != 2
        or not isinstance(args[1], str)
        or args[1].startswith("__")
    ):
        raise ValueError("getattr can only be used to decode bound methods.")

    obj, name = args
    # inspect statically, so that properties are not run
    static = inspect.getattr_static(obj, name, None)
    if not (inspect.isfunction(static) or isinstance(static, classmethod)):
        raise ValueError(f"{name} is not a method and cannot be decoded.")

    method = getattr(obj, name)
    if not inspect.ismethod(method):
        raise ValueError(f"{name} is not a method and cannot be decoded.")
    return method


def decode(r: Any) -> Any:
    """
    Decodes a value from an intermediate representation `r`.

    .. warning::

       Only decode trusted data; see :func:`allow_decode_namespace`.

    Parameters
    ----------
    r
        An intermediate representation to be decoded.

    Returns
    -------
    Any
        A Python data structure corresponding to the decoded version of ``r``.

    See Also
    --------
    encode
        Inverse function.
    """
    return _decode(r, 0, _current_namespaces())


def _decode(r: Any, depth: int, namespaces: FrozenSet[str]) -> Any:
    if depth > MAX_DECODE_DEPTH:
        raise ValueError(
            f"Maximum serde decoding depth of {MAX_DECODE_DEPTH} exceeded."
        )

    def recurse(value: Any) -> Any:
        return _decode(value, depth + 1, namespaces)

    # structural recursion over the possible shapes of r
    if isinstance(r, dict) and "__kind__" in r:
        kind = r["__kind__"]
        if kind not in (Kind.Type, Kind.Instance, Kind.Stateful):
            raise ValueError(f"Unknown kind {kind}.")

        name = cast(str, r.get("class"))  # checked by `_check_name`
        _check_name(name, kind, namespaces)
        cls = cast(Any, locate(name))
        if cls is None:
            raise ValueError(f"Cannot locate {name}.")

        if kind == Kind.Type:
            # `Kind.Type` returns the located object without calling it.
            if not _is_type_ref_safe(cls, name, namespaces):
                raise ValueError(
                    f"{name} is not a serde-decodable type reference."
                    + _hint(name)
                )
            return cls

        # `Kind.Instance` and `Kind.Stateful` both instantiate `cls`.
        if not _is_decode_safe(cls, name, namespaces):
            raise ValueError(
                f"{name} is not a serde-decodable type and cannot be "
                "instantiated during decoding." + _hint(name)
            )

        # `encode` only emits `Stateful` subclasses, never the base class
        if kind == Kind.Stateful and not (
            isinstance(cls, type)
            and issubclass(cls, Stateful)
            and cls is not Stateful
        ):
            raise ValueError(f"{name} is not a serde.Stateful type.")

        args = recurse(r.get("args", []))
        kwargs = recurse(r.get("kwargs", {}))

        if kind == Kind.Instance:
            if cls is partial:
                _check_partial(args, namespaces)
            elif cls is getattr:
                return _decode_getattr(args, kwargs)
            elif any(cls is c for c in _decode_containers):
                _check_container(cls, args, kwargs)
            return cls(*args, **kwargs)

        # Kind.Stateful
        obj = cls.__new__(cls)
        obj.__dict__.update(kwargs)
        return obj

    if isinstance(r, dict):
        return valmap(recurse, r)

    if isinstance(r, list):
        return [recurse(value) for value in r]

    return r
