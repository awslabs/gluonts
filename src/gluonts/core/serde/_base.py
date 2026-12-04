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
from enum import Enum
from functools import singledispatch, partial
from pathlib import PurePath
from pydoc import locate
from typing import Any, Dict, Iterable, NamedTuple, Set, Tuple, cast

import numpy as np
import toolz
from toolz.dicttoolz import valmap

from gluonts.core import fqname_for
from gluonts.pydantic import BaseModel

bad_type_msg = textwrap.dedent(
    """
    Cannot serialize type {}. See the documentation of the `encode` and
    `validate` functions at

        http://gluon-ts.mxnet.io/api/gluonts/gluonts.html

    and the Python documentation of the `__getnewargs_ex__` magic method at

        https://docs.python.org/3/library/pickle.html#object.__getnewargs_ex__

    for more information how to make this type serializable.
    """
).lstrip()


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


decode_disallow = [
    eval,
    exec,
    compile,
    open,
    input,
]

MAX_DECODE_DEPTH = 64


# `decode` fails closed: names are checked before `pydoc.locate` imports them,
# and located objects must be defined (not re-exported) in an allowed module.

# Builtins that `encode` emits directly (tuples/sets, methods via `getattr`,
# `functools.partial`).
decode_allow_builtins = frozenset(
    {tuple, set, frozenset, list, dict, getattr, partial}
)

# Only built from plain lists/dicts: never iterate decoded objects.
_decode_containers = (tuple, set, frozenset, list, dict)

# Fully-qualified names of the constructors emitted by the registered `encode`
# implementations (see serde/np.py, serde/pd.py, mx/serde.py,
# zebras/_period.py). Backends that add new `encode.register` handlers must add
# their target here as well.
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

# Types allowed as ``Kind.Type``, in addition to numpy scalar types.
decode_allow_builtin_types = frozenset(
    {bool, int, float, complex, str, bytes, tuple, list, dict, set, frozenset}
)

# Non-GluonTS functions allowed as ``Kind.Type``, e.g. ``agg_fun=np.nanmean``
# (numpy ufuncs are allowed as well, see `_is_type_ref_safe`).
_numpy_reducers = """
    mean nanmean median nanmedian average sum nansum prod nanprod min nanmin
    amin max nanmax amax ptp std nanstd var nanvar
""".split()
decode_allow_functions = (toolz.identity,) + tuple(
    getattr(np, name) for name in _numpy_reducers if hasattr(np, name)
)

# Third-party packages whose subclasses of the given base classes are allowed as
# ``Kind.Type``; registered by the extensions that use them, see
# `_allow_type_references`.
_decode_type_bases: Dict[str, Tuple[type, ...]] = {}

# Never decoded: these call stored callables, unpickle, eval or run processes.
decode_deny_prefixes = (
    "gluonts.shell",
    "gluonts.ext.r_forecast._predictor.RBasePredictor",
    "gluonts.itertools.Map",
    "gluonts.itertools.StarMap",
    "gluonts.itertools.Filter",
    "gluonts.itertools.Cached",
    "gluonts.itertools.PickleCached",
    "gluonts.dataset.artificial.recipe.Eval",
)

# Only resolved once registered with `allow_decode_namespace` (unreviewed code).
decode_opt_in_prefixes = ("gluonts.nursery",)

# Plain dataclasses that set `__init_passed_kwargs__` themselves.
decode_allow_dataclasses = frozenset({"gluonts.transform._base.Chain"})

# Modules whose classes and functions `decode` resolves (extend with
# `allow_decode_namespace` or the `GLUONTS_DECODE_NAMESPACES` environment
# variable). AutoGluon saves its time features in predictors.
_decode_default_namespaces = frozenset(
    {
        "gluonts",
        "autogluon.timeseries.utils.datetime.time_features",
    }
)
_decode_allow_namespaces = set(_decode_default_namespaces)
_DECODE_NAMESPACES_ENV = "GLUONTS_DECODE_NAMESPACES"

_HINT = (
    " Only load models from trusted sources; to load your own components, "
    "see `gluonts.core.serde.allow_decode_namespace`."
)

_decode_allow_builtin_names = frozenset(map(fqname_for, decode_allow_builtins))
_decode_allow_type_names = frozenset(
    map(fqname_for, decode_allow_builtin_types)
) | frozenset(map(fqname_for, decode_allow_functions))


class _DecodeNamespace:
    """Registration returned by `allow_decode_namespace`."""

    def __init__(self, name: str, added: bool) -> None:
        self.name = name
        self._added = added

    def __enter__(self) -> "_DecodeNamespace":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        if self._added:
            _decode_allow_namespaces.discard(self.name)


def allow_decode_namespace(name: str) -> _DecodeNamespace:
    """
    Allow :func:`decode` to resolve classes and functions defined in module
    ``name``, e.g. user-defined components. Only register trusted code.

    Used as a context manager, the registration is removed on exit::

        with serde.allow_decode_namespace("my_project"):
            predictor = Predictor.deserialize(path)

    Namespaces can also be listed, comma-separated, in the
    ``GLUONTS_DECODE_NAMESPACES`` environment variable.
    """
    _validate_namespace(name)
    added = name not in _decode_allow_namespaces
    _decode_allow_namespaces.add(name)
    return _DecodeNamespace(name, added)


def _validate_namespace(name: Any) -> None:
    if not isinstance(name, str) or (
        name != "__main__"
        and any(not part or part.startswith("__") for part in name.split("."))
    ):
        raise ValueError(f"Invalid namespace {name!r}.")
    if name.split(".")[0] in sys.stdlib_module_names or _matches(
        name, decode_deny_prefixes
    ):
        raise ValueError(f"Namespace {name!r} cannot be allowed for decoding.")


def _allowed_namespaces() -> Set[str]:
    namespaces = set(_decode_allow_namespaces)
    for name in os.environ.get(_DECODE_NAMESPACES_ENV, "").split(","):
        name = name.strip()
        if name:
            _validate_namespace(name)
            namespaces.add(name)
    return namespaces


def _is_allowed_name(name: str) -> bool:
    """Whether ``name`` (a module or object path) is in an allowed module."""
    allowed = _allowed_namespaces()
    if not _matches(name, allowed):
        return False
    if _matches(name, decode_opt_in_prefixes):
        # needs its own registration, e.g. `gluonts.nursery.my_model`
        return any(
            _matches(namespace, decode_opt_in_prefixes)
            and _matches(name, [namespace])
            for namespace in allowed
        )
    return True


def _allow_type_references(package: str, *bases: type) -> None:
    """
    Allow subclasses of ``bases`` defined in ``package`` as ``Kind.Type``; used
    by extensions that take such classes as arguments.
    """
    _decode_type_bases[package] = _decode_type_bases.get(package, ()) + bases


def _type_bases_for(name: str) -> Tuple[type, ...]:
    return tuple(
        base
        for package, bases in _decode_type_bases.items()
        if _matches(name, [package])
        for base in bases
    )


def _matches(name: str, prefixes: Iterable[str]) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def _qualified_name(obj: Any) -> Any:
    module = getattr(obj, "__module__", None)
    qualname = getattr(obj, "__qualname__", None)
    if isinstance(module, str) and isinstance(qualname, str):
        return f"{module}.{qualname}"
    return None


def _in_allowed_namespace(obj: Any) -> bool:
    """Whether ``obj`` is defined (not re-exported) in an allowed module."""
    module = getattr(obj, "__module__", None)
    return isinstance(module, str) and _is_allowed_name(module)


def _is_denied(obj: Any, class_name: str) -> bool:
    if _matches(class_name, decode_deny_prefixes):
        return True
    if any(obj is disallowed for disallowed in decode_disallow):
        return True
    name = _qualified_name(obj)
    return name is not None and _matches(name, decode_deny_prefixes)


def _check_class_name(class_name: Any, kind: Any) -> None:
    """Reject names that `encode` would not produce, before importing them."""
    if not isinstance(class_name, str) or not class_name:
        raise ValueError(f"Invalid class name {class_name!r}.")

    parts = class_name.split(".")
    # no dunder traversal (`__init__`, ...), except a leading `__main__`
    if any(
        not part
        or (part.startswith("__") and not (i == 0 and part == "__main__"))
        for i, part in enumerate(parts)
    ):
        raise ValueError(f"{class_name} is not a serde-decodable name.")

    if _matches(class_name, decode_deny_prefixes):
        raise ValueError(f"{class_name} cannot be decoded.")

    if (
        class_name in decode_allow_fqnames
        or class_name in _decode_allow_builtin_names
        or _is_allowed_name(class_name)
        or (kind == Kind.Instance and parts[0] == "pathlib")
        or (
            kind == Kind.Type
            and (
                class_name in _decode_allow_type_names
                or _matches(class_name, _decode_type_bases)
                # numpy scalar types, e.g. `numpy.float32`
                or (len(parts) == 2 and parts[0] == "numpy")
            )
        )
    ):
        return

    raise ValueError(f"{class_name} is not a serde-decodable name." + _HINT)


def _is_decode_safe(cls: Any, class_name: str) -> bool:
    """
    Whether ``cls`` (located from ``class_name``) is a type that
    :func:`decode` should instantiate. Only targets that :func:`encode` is
    known to produce are allowed.
    """
    if _is_denied(cls, class_name):
        return False

    if class_name in decode_allow_fqnames:
        return True

    if any(cls is allowed for allowed in decode_allow_builtins):
        return True

    # everything else `encode` emits as an instance is a class
    if not isinstance(cls, type):
        return False

    if issubclass(cls, PurePath):
        return cls.__module__.split(".")[0] == "pathlib"

    if not _in_allowed_namespace(cls):
        return False

    # classes that explicitly opt into serde
    if issubclass(cls, (Stateless, Stateful, BaseModel)):
        return True

    # NamedTuple subclasses, encoded as instances
    if (
        issubclass(cls, tuple)
        and hasattr(cls, "_fields")
        and hasattr(cls, "_make")
    ):
        return True

    # `@validated` classes carry the pydantic model on their wrapped __init__;
    # this marker is attached at import time (see component.validated).
    if getattr(cls.__init__, "Model", None) is not None:
        return True

    # `serde.dataclass` classes are turned into pydantic dataclasses at import
    # time, which attach this marker (see serde._dataclass).
    if hasattr(cls, "__pydantic_model__") or hasattr(
        cls, "__pydantic_fields__"
    ):
        return True

    # classes that expose their init kwargs, or are reconstructable via the
    # pickle `__getnewargs_ex__` protocol -- both are encoding paths `encode`
    # relies on for such types
    if hasattr(cls, "__init_passed_kwargs__") or hasattr(
        cls, "__getnewargs_ex__"
    ):
        return True

    return _qualified_name(cls) in decode_allow_dataclasses


def _is_type_ref_safe(obj: Any, class_name: str) -> bool:
    """Whether :func:`decode` may return ``obj`` for ``Kind.Type``."""
    if _is_denied(obj, class_name):
        return False

    if class_name in decode_allow_fqnames:
        return True

    if any(obj is allowed for allowed in decode_allow_functions):
        return True

    if isinstance(obj, type):
        if any(obj is allowed for allowed in decode_allow_builtin_types):
            return True
        if issubclass(obj, (np.generic, np.dtype)):
            return True
        bases = _type_bases_for(class_name)
        return _in_allowed_namespace(obj) or (
            bool(bases) and issubclass(obj, bases)
        )

    if isinstance(obj, np.ufunc):
        return True

    # plain Python functions, e.g. `gluonts.time_feature.hour_of_day`
    if inspect.isfunction(obj):
        return _in_allowed_namespace(obj)

    return False


def _check_partial(args: Any) -> None:
    if not args:
        raise ValueError("functools.partial requires a target.")
    target = args[0]
    target_name = _qualified_name(target) or repr(target)
    if any(target is t for t in (partial, getattr)) or not _is_decode_safe(
        target, target_name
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
    return _decode(r, 0)


def _decode(r: Any, depth: int) -> Any:
    if depth > MAX_DECODE_DEPTH:
        raise ValueError(
            f"Maximum serde decoding depth of {MAX_DECODE_DEPTH} exceeded."
        )

    # structural recursion over the possible shapes of r
    if isinstance(r, dict) and "__kind__" in r:
        kind = r["__kind__"]
        if kind not in (Kind.Type, Kind.Instance, Kind.Stateful):
            raise ValueError(f"Unknown kind {kind}.")

        class_name = cast(str, r.get("class"))  # checked below
        _check_class_name(class_name, kind)

        cls = cast(Any, locate(class_name))

        if cls is None:
            raise ValueError(f"Cannot locate {class_name}.")
        if any(cls is disallowed for disallowed in decode_disallow):
            raise ValueError(f"{class_name} cannot be run.")

        if kind == Kind.Type:
            # `Kind.Type` returns the located object without calling it.
            if not _is_type_ref_safe(cls, class_name):
                raise ValueError(
                    f"{class_name} is not a serde-decodable type reference."
                    + _HINT
                )
            return cls

        # `Kind.Instance` and `Kind.Stateful` both instantiate `cls`, so it is
        # restricted to the types `encode` can produce.
        if not _is_decode_safe(cls, class_name):
            raise ValueError(
                f"{class_name} is not a serde-decodable type and "
                "cannot be instantiated during decoding." + _HINT
            )

        # `encode` only emits `Stateful` subclasses, never the base class
        if kind == Kind.Stateful and not (
            isinstance(cls, type)
            and issubclass(cls, Stateful)
            and cls is not Stateful
        ):
            raise ValueError(f"{class_name} is not a serde.Stateful type.")

        args = _decode(r.get("args", []), depth + 1)
        kwargs = _decode(r.get("kwargs", {}), depth + 1)

        if kind == Kind.Instance:
            if cls is partial:
                _check_partial(args)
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
        return valmap(lambda value: _decode(value, depth + 1), r)

    if isinstance(r, list):
        return [_decode(value, depth + 1) for value in r]

    return r
