"""Szybkie testy ataków i modelu. Nie wymagają zbioru CIFAR-10."""

import pytest
import torch

from src.attacks.fgsm import fgsm_attack
from src.attacks.pgd import pgd_attack
from src.models.cnn import CNN
from src.utils.reproducibility import make_generator, set_seed

MEAN = [0.4914, 0.4822, 0.4465]
STD = [0.2470, 0.2435, 0.2616]
mean = torch.tensor(MEAN).view(1, 3, 1, 1)
std = torch.tensor(STD).view(1, 3, 1, 1)


@pytest.fixture
def setup():
    set_seed(0)
    model = CNN().eval()
    pixels = torch.rand(8, 3, 32, 32)
    return model, (pixels - mean) / std, torch.arange(8)


def run(name, model, x, y, epsilon, seed=1, alpha=None):
    if name == "fgsm":
        return fgsm_attack(model, x, y, epsilon, mean, std)
    return pgd_attack(model, x, y, epsilon, alpha or epsilon / 4, 10, MEAN, STD,
                      random_start=True, generator=make_generator(seed))


def test_model_output_shape(setup):
    model, x, _ = setup
    assert model(x).shape == (8, 10)


@pytest.mark.parametrize("name", ["fgsm", "pgd"])
@pytest.mark.parametrize("epsilon", [0.01, 0.08])
def test_perturbation_stays_in_bounds(setup, name, epsilon):
    model, x, y = setup
    adversarial = run(name, model, x, y, epsilon)
    difference = ((adversarial - x) * std).abs().max().item()
    pixels = adversarial * std + mean
    assert 0 < difference <= epsilon + 1e-5
    assert pixels.min() >= -1e-5 and pixels.max() <= 1 + 1e-5


@pytest.mark.parametrize("name", ["fgsm", "pgd"])
def test_attack_increases_loss_and_keeps_weights(setup, name):
    model, x, y = setup
    before = [p.clone() for p in model.parameters()]
    loss = torch.nn.functional.cross_entropy
    adversarial = run(name, model, x, y, 0.02)
    assert loss(model(adversarial), y) > loss(model(x), y)
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    assert all(p.grad is None for p in model.parameters())


def test_pgd_is_repeatable_for_seed(setup):
    model, x, y = setup
    first = run("pgd", model, x, y, 0.02, seed=5)
    assert torch.equal(first, run("pgd", model, x, y, 0.02, seed=5))
    assert not torch.equal(first, run("pgd", model, x, y, 0.02, seed=6))
