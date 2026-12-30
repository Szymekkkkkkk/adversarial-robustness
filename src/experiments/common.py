"""Wspólne funkcje dla badań metaparametrów i powtórzeń z różnymi seedami.

Dane są trzymane w pamięci jako tensory, dzięki czemu wiele krótkich treningów
wykonuje się szybciej niż przez DataLoader. Na CPU treningi używają bfloat16
(autocast), natomiast końcowa ewaluacja zawsze odbywa się w float32.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision

from src.attacks.fgsm import fgsm_attack
from src.attacks.pgd import pgd_attack
from src.models.cnn import CNN
from src.utils.reproducibility import make_generator, set_seed


PROJECT_DIR = Path(__file__).resolve().parents[2]
METRICS_DIR = PROJECT_DIR / "results" / "metrics"
STUDY_MODELS_DIR = PROJECT_DIR / "results" / "models" / "studies"

MEAN = [0.4914, 0.4822, 0.4465]
STD = [0.2470, 0.2435, 0.2616]
SPLIT_SEED = 42
EPSILONS = [0.01, 0.02, 0.04, 0.08]
PGD_STEPS = 10


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = get_device()
_MEAN = torch.tensor(MEAN, device=DEVICE).view(1, 3, 1, 1)
_STD = torch.tensor(STD, device=DEVICE).view(1, 3, 1, 1)


def load_tensors(train=True):
    """Zwraca znormalizowane obrazy (N, 3, 32, 32) i etykiety."""
    dataset = torchvision.datasets.CIFAR10(
        root=str(PROJECT_DIR / "data"), train=train, download=True
    )
    images = torch.from_numpy(np.asarray(dataset.data)).permute(0, 3, 1, 2)
    images = images.float().div(255).to(DEVICE)
    images = (images - _MEAN) / _STD
    labels = torch.tensor(dataset.targets, device=DEVICE)
    return images.contiguous(memory_format=torch.channels_last), labels


def train_val_indices():
    """Ten sam podział 45 000 / 5 000 co w src/utils/data_loader.py."""
    order = torch.randperm(50000, generator=make_generator(SPLIT_SEED))
    return order[:45000], order[45000:]


def autocast():
    return torch.autocast("cpu", torch.bfloat16, enabled=DEVICE.type == "cpu")


def make_adversarial(model, images, labels, attack, epsilon, generator=None):
    if attack == "none" or epsilon == 0:
        return images
    if attack == "fgsm":
        return fgsm_attack(model, images, labels, epsilon, _MEAN, _STD)
    if attack == "pgd":
        return pgd_attack(
            model, images, labels, epsilon, epsilon / 4, PGD_STEPS,
            MEAN, STD, random_start=True, generator=generator
        )
    raise ValueError(f"Nieznany atak: {attack}")


def accuracy(model, images, labels, attack="none", epsilon=0.0,
             generator=None, batch_size=250):
    model.eval()
    correct = 0
    for start in range(0, len(labels), batch_size):
        x = images[start:start + batch_size]
        y = labels[start:start + batch_size]
        x = make_adversarial(model, x, y, attack, epsilon, generator)
        with torch.no_grad():
            correct += (model(x).argmax(1) == y).sum().item()
    return 100 * correct / len(labels)


def new_model(dropout=0.3):
    return CNN(num_classes=10, dropout=dropout).to(
        DEVICE, memory_format=torch.channels_last
    )


def train_epoch(model, optimizer, images, labels, indices, batch_size,
                shuffle_generator, attack="none", epsilon=0.0,
                attack_generator=None):
    """Jedna epoka; zwraca średnią stratę i dokładność na danych treningowych."""
    criterion = nn.CrossEntropyLoss()
    order = indices[torch.randperm(len(indices), generator=shuffle_generator)]
    loss_sum, correct = 0.0, 0

    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size].to(DEVICE)
        x, y = images[batch], labels[batch]

        with autocast():
            model.eval()
            x = make_adversarial(model, x, y, attack, epsilon, attack_generator)
            model.train()
            outputs = model(x)
            loss = criterion(outputs, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * len(y)
        correct += (outputs.argmax(1) == y).sum().item()

    return loss_sum / len(order), 100 * correct / len(order)


__all__ = [
    "DEVICE", "EPSILONS", "METRICS_DIR", "STUDY_MODELS_DIR", "accuracy",
    "autocast", "load_tensors", "make_generator", "new_model", "set_seed",
    "train_epoch", "train_val_indices",
]
