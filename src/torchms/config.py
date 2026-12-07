"""Values of a configuration read from a YAML file, checked against a dataclass.

The configurations of torchms are frozen dataclasses: the content of a file is
built into one with _build, which checks the fields and the type of each value.
The pretrained models (torchms.models.estimator.config) and the pipelines of
selections (torchms.data.selection) are read this way.

This module imports nothing from torchms: any part of it can use it.
"""

from __future__ import annotations

import dataclasses
import types
from typing import Any, Mapping, Union, get_args, get_origin, get_type_hints


class InvalidConfig(Exception):
    """Raised when a configuration does not have the fields of its dataclass."""


def _named(path: str) -> str:
    return f'"{path}"' if path else "the configuration"


def _build(hint: Any, value: Any, path: str) -> Any:
    """Value of a field of a configuration, from what the file has for it.

    Args:
        hint: Type of the field.
        value: Value read from the file.
        path: Name of the field in the file, with dots, for the errors.
    """
    # pylint: disable=too-many-return-statements
    if dataclasses.is_dataclass(hint) and isinstance(hint, type):
        if not isinstance(value, Mapping):
            raise InvalidConfig(f"{_named(path)} must be a section")

        hints = get_type_hints(hint)
        fields = {field.name: field for field in dataclasses.fields(hint)}
        prefix = f"{path}." if path else ""

        unknown = sorted(set(value) - set(fields))
        if unknown:
            raise InvalidConfig(f"unknown fields {unknown} in {_named(path)}")

        missing = sorted(
            name
            for name, field in fields.items()
            if name not in value
            and field.default is dataclasses.MISSING
            and field.default_factory is dataclasses.MISSING
        )
        if missing:
            raise InvalidConfig(f"missing fields {missing} in {_named(path)}")

        return hint(
            **{
                name: _build(hints[name], given, prefix + name)
                for name, given in value.items()
            }
        )

    origin = get_origin(hint)

    if origin in (Union, types.UnionType):
        none = type(None)
        if value is None and none in get_args(hint):
            return None
        (inner,) = [arg for arg in get_args(hint) if arg is not none]

        return _build(inner, value, path)

    if origin is tuple:
        if not isinstance(value, (list, tuple)):
            raise InvalidConfig(f"{_named(path)} must be a list")

        inner = get_args(hint)
        if len(inner) == 2 and inner[1] is Ellipsis:
            inner = (inner[0],) * len(value)
        if len(inner) != len(value):
            raise InvalidConfig(f"{_named(path)} must have {len(inner)} values")

        return tuple(
            _build(arg, item, f"{path}[{i}]")
            for i, (arg, item) in enumerate(zip(inner, value))
        )

    if hint is float and isinstance(value, int) and not isinstance(value, bool):
        return float(value)

    # the exact type: True is not an integer of a configuration
    # pylint: disable-next=unidiomatic-typecheck
    if hint in (bool, int, float, str) and type(value) is not hint:
        raise InvalidConfig(
            f"{_named(path)} must be {hint.__name__}, found {type(value).__name__}"
        )

    # a mapping by nature, or a type which is not checked
    return value
