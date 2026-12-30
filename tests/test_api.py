"""Walidacja parametrów ataku przyjmowanych przez API."""

import pytest
from pydantic import ValidationError

from backend.app.schemas.attack import AttackRequest


def request(**changes):
    return AttackRequest(**({"model": "baseline", "attack": "PGD"} | changes))


def test_defaults():
    assert request().steps == 10 and request().seed == 42


@pytest.mark.parametrize("changes", [
    {"epsilon": 0.005, "alpha": 0.01}, {"steps": 51}, {"epsilon": 0.5},
    {"sample_count": 0}, {"model": "inny"},
])
def test_invalid_parameters_are_rejected(changes):
    with pytest.raises(ValidationError):
        request(**changes)
