"""Validation of JSON values supplied by external callers."""

import pytest

from operator_core._json_values import validate_json_values


@pytest.mark.parametrize("kind", ["list", "dict"])
def test_cyclic_values_are_rejected(kind):
    value = [] if kind == "list" else {}
    if isinstance(value, list):
        value.append(value)
    else:
        value["self"] = value
    with pytest.raises(ValueError, match="Cyclic JSON"):
        validate_json_values(value)


def test_repeated_shared_value_is_not_a_cycle():
    shared = {"text": "valid"}
    validate_json_values([shared, shared])


def test_deeply_shared_values_do_not_require_expanding_every_path():
    value = {"text": "valid"}
    for _ in range(30):
        value = [value, value]
    validate_json_values(value)


@pytest.mark.parametrize("value", [{1: "non-string key"}, {"bad": {1, 2}}, {"bad": ("tuple",)}])
def test_non_json_values_are_rejected(value):
    with pytest.raises(ValueError, match="JSON"):
        validate_json_values(value)

