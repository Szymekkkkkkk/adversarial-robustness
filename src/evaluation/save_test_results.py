"""Zapisuje dokładność i stratę modelu bazowego na zbiorze testowym.

Plik final_test_results.json tworzy src/train.py. Ten skrypt odtwarza go
z zapisanych wag, bez ponownego treningu. Najlepszej dokładności walidacyjnej
nie da się odczytać z wag, dlatego jest podana wartość z raportu.
"""

import json

import torch.nn as nn

from src.evaluation.evaluate_defense import load_model
from src.train import evaluate
from src.utils.data_loader import get_data_loaders
from pathlib import Path


def main():
    project_dir = Path(__file__).resolve().parents[2]
    _, _, test_loader = get_data_loaders()
    model = load_model("cnn_baseline_validated.pth", project_dir)
    loss, accuracy = evaluate(model, test_loader, nn.CrossEntropyLoss())

    output = project_dir / "results" / "metrics" / "final_test_results.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "seed": 42,
        "best_validation_accuracy": 79.18,
        "best_validation_accuracy_source": "reports/experimental_results.md",
        "test_loss": loss,
        "test_accuracy": accuracy,
    }, indent=4))
    print(f"Test accuracy: {accuracy:.2f}%  loss: {loss:.4f}")


if __name__ == "__main__":
    main()
