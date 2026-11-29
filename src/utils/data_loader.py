
import torch
import torchvision
import torchvision.transforms as transforms

from torch.utils.data import DataLoader, random_split
from pathlib import Path


def get_data_loaders(batch_size=128):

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
        download=False,
        transform=transform
    )

    test_dataset = torchvision.datasets.CIFAR10(
        root=str(data_dir),
        train=False,
        download=False,
        transform=transform
    )

    # Podział treningu na train i validation
    generator = torch.Generator().manual_seed(42)

    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [45000, 5000],
        generator=generator
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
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
