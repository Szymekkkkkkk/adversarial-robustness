"""Walidacja parametrów ataku i wybór próbki pokazywanej w aplikacji."""

import pytest
import torch
from pydantic import ValidationError

from backend.app.schemas.attack import AttackRequest
from backend.app.services.attack_service import select_example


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


@pytest.mark.parametrize("clean, adversarial, expected", [
    ([5, 1, 2], [5, 1, 0], (2, 2)),  # próbka oszukana ma pierwszeństwo
    ([5, 1, 2], [5, 1, 2], (1, 1)),  # nic nie oszukano: poprawna próbka
    ([5, 0, 0], [3, 1, 2], (0, 0)),  # model mylił się na wszystkich
])
def test_select_example(clean, adversarial, expected):
    labels = torch.tensor([3, 1, 2])
    result = select_example(torch.tensor(clean), torch.tensor(adversarial), labels)
    assert result == expected
