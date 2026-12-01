import torch
import torch.nn as nn
import torch.optim as optim

import json

from pathlib import Path

from src.models.cnn import CNN
from src.utils.data_loader import get_data_loaders
from src.utils.reproducibility import DEFAULT_SEED, set_seed


# Wybór urządzenia
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


# Parametry eksperymentu
BATCH_SIZE = 128
EPOCHS = 15
LEARNING_RATE = 0.001
SEED = DEFAULT_SEED


def evaluate(model, loader, criterion):

    model.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            # CrossEntropyLoss domyślnie zwraca średnią stratę batcha.
            # Mnożymy ją przez liczbę próbek, aby uwzględnić też
            # ewentualnie mniejszy ostatni batch.
            running_loss += loss.item() * labels.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    average_loss = running_loss / total
    accuracy = 100 * correct / total

    return average_loss, accuracy


def train():

    # Ustaw seed przed utworzeniem DataLoadera i inicjalizacją modelu.
    set_seed(SEED)

    train_loader, val_loader, test_loader = get_data_loaders(
        batch_size=BATCH_SIZE,
        seed=SEED
    )

    print("Urządzenie:", device)
    print("Seed:", SEED)
    print("Próbki treningowe:", len(train_loader.dataset))
    print("Próbki walidacyjne:", len(val_loader.dataset))
    print("Próbki testowe:", len(test_loader.dataset))

    model = CNN(num_classes=10).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_loss": [],
        "val_accuracy": []
    }

    best_val_accuracy = 0.0

    project_dir = Path(__file__).resolve().parents[1]

    models_dir = project_dir / "results" / "models"
    metrics_dir = project_dir / "results" / "metrics"

    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    best_model_path = models_dir / "cnn_baseline_validated.pth"

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            # Ważenie straty rozmiarem batcha zapewnia poprawną
            # średnią również wtedy, gdy ostatni batch jest mniejszy.
            running_loss += loss.item() * labels.size(0)

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / total
        train_accuracy = 100 * correct / total

        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        # Zachowanie najlepszego modelu
        if val_accuracy > best_val_accuracy:

            best_val_accuracy = val_accuracy

            torch.save(
                model.state_dict(),
                best_model_path
            )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.2f}% "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.2f}%"
        )

    # Zapis historii treningu
    history_path = metrics_dir / "training_history_validated.json"

    with open(history_path, "w") as file:
        json.dump(history, file, indent=4)

    # Końcowa ocena najlepszego modelu na zbiorze testowym
    model.load_state_dict(
        torch.load(best_model_path, map_location=device)
    )

    test_loss, test_accuracy = evaluate(
        model,
        test_loader,
        criterion
    )

    final_results = {
        "seed": SEED,
        "best_validation_accuracy": best_val_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy
    }

    with open(metrics_dir / "final_test_results.json", "w") as file:
        json.dump(final_results, file, indent=4)

    print("\\nNajlepsza walidacja:", f"{best_val_accuracy:.2f}%")
    print("Końcowa Test Accuracy:", f"{test_accuracy:.2f}%")
    print("Seed zapisany w wynikach:", SEED)
    print("\\nTrening zakończony!")
    print("Najlepszy model zapisany.")
    print("Historia treningu zapisana.")
    print("Wyniki testowe zapisane.")


if __name__ == "__main__":
    train()
