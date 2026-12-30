import torch
import torchvision
import torchvision.transforms as transforms

from torch.utils.data import DataLoader, random_split
from pathlib import Path

from src.utils.reproducibility import DEFAULT_SEED, make_generator


def get_data_loaders(batch_size=128, seed=DEFAULT_SEED):
    """Create reproducible CIFAR-10 train, validation and test loaders.

    Zbiór jest pobierany automatycznie do katalogu data/, jeśli go tam nie ma.

    Args:
        batch_size: Number of images in each batch.
        seed: Seed controlling the train/validation split and train shuffling.
    """
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size musi być dodatnią liczbą całkowitą.")

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed musi być nieujemną liczbą całkowitą.")

    project_dir = Path(__file__).resolve().parents[2]
    data_dir = project_dir / "data"

    mean = [0.4914, 0.4822, 0.4465]
    std = [0.2470, 0.2435, 0.2616]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    full_train_dataset = torchvision.datasets.CIFAR10(
        root=str(data_dir),
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root=str(data_dir),
        train=False,
        download=True,
        transform=transform
    )

    # Osobny generator zapewnia powtarzalny podział train/validation.
    split_generator = make_generator(seed)

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [45000, 5000],
        generator=split_generator
    )

    # Osobny generator kontroluje losową kolejność próbek w kolejnych epokach.
    # Jego stan jest zużywany stopniowo przez DataLoader.
    train_generator = make_generator(seed + 1)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader
