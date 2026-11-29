
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score
)

from src.models.cnn import CNN
from src.utils.data_loader import get_data_loaders


# Urządzenie
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


def evaluate_baseline():

    project_dir = Path(__file__).resolve().parents[2]

    train_loader, val_loader, test_loader = (
        get_data_loaders()
    )

    classes = train_loader.dataset.dataset.classes

    # Wczytanie najlepszego modelu
    model = CNN(num_classes=10).to(device)

    model_path = (
        project_dir / "results" / "models"
        / "cnn_baseline_validated.pth"
    )

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.numpy()
            )

    # Metryki
    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    print("\nTEST ACCURACY:", round(accuracy * 100, 2), "%")

    print("\nRAPORT KLASYFIKACJI:")

    report = classification_report(
        all_labels,
        all_predictions,
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    print(
        classification_report(
            all_labels,
            all_predictions,
            target_names=classes,
            zero_division=0
        )
    )

    # Zapis metryk
    results_dir = project_dir / "results" / "metrics"
    figures_dir = project_dir / "results" / "figures"

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(report).transpose().to_csv(
        results_dir / "classification_report.csv"
    )

    # Confusion Matrix
    cm = confusion_matrix(
        all_labels,
        all_predictions
    )

    plt.figure(figsize=(11, 9))

    plt.imshow(cm, cmap="Blues")

    plt.title("Confusion Matrix - CNN Baseline")
    plt.xlabel("Predicted class")
    plt.ylabel("True class")

    plt.xticks(range(10), classes, rotation=45)
    plt.yticks(range(10), classes)

    plt.colorbar()

    for i in range(10):
        for j in range(10):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                fontsize=8
            )

    plt.tight_layout()

    plt.savefig(
        figures_dir / "confusion_matrix_baseline.png",
        dpi=300
    )

    plt.show()

    print("\nAnaliza zakończona.")
    print("Raport zapisany.")
    print("Confusion Matrix zapisana.")


if __name__ == "__main__":
    evaluate_baseline()
