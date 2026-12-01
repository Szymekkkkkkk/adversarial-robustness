import json
import torch
import torch.nn as nn
import torch.optim as optim

from pathlib import Path

from src.models.cnn import CNN
from src.utils.data_loader import get_data_loaders
from src.attacks.fgsm import fgsm_attack
from src.utils.reproducibility import DEFAULT_SEED, set_seed


# ==========================================
# KONFIGURACJA
# ==========================================

EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 0.001
EPSILON = 0.01
SEED = DEFAULT_SEED

MEAN = [0.4914, 0.4822, 0.4465]
STD = [0.2470, 0.2435, 0.2616]


# ==========================================
# URZĄDZENIE
# ==========================================

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


mean = torch.tensor(
    MEAN, device=device
).view(1, 3, 1, 1)

std = torch.tensor(
    STD, device=device
).view(1, 3, 1, 1)


# ==========================================
# WALIDACJA
# ==========================================

def validate_model(model, val_loader, criterion):

    model.eval()

    total_loss = 0.0
    correct_clean = 0
    correct_adversarial = 0
    total = 0

    for images, labels in val_loader:

        images = images.to(device)
        labels = labels.to(device)

        # Czyste obrazy
        with torch.no_grad():
            outputs = model(images)
            clean_predictions = outputs.argmax(dim=1)

        # Generowanie obrazów FGSM
        adversarial_images = fgsm_attack(
            model=model,
            images=images,
            labels=labels,
            epsilon=EPSILON,
            mean=mean,
            std=std
        )

        # Ocena obrazów adversarialnych
        with torch.no_grad():

            outputs_adv = model(adversarial_images)

            loss = criterion(outputs_adv, labels)

            adversarial_predictions = (
                outputs_adv.argmax(dim=1)
            )

        total_loss += loss.item() * labels.size(0)

        correct_clean += (
            clean_predictions == labels
        ).sum().item()

        correct_adversarial += (
            adversarial_predictions == labels
        ).sum().item()

        total += labels.size(0)

    clean_accuracy = 100 * correct_clean / total
    robust_accuracy = 100 * correct_adversarial / total
    average_loss = total_loss / total

    return average_loss, clean_accuracy, robust_accuracy


# ==========================================
# ADVERSARIAL TRAINING
# ==========================================

def train_adversarial():

    # Ustaw seed przed utworzeniem loaderów i modelu.
    set_seed(SEED)

    project_dir = Path(__file__).resolve().parents[2]

    print("====================================")
    print("FGSM ADVERSARIAL TRAINING")
    print("====================================")

    print("Urządzenie:", device)
    print("Seed:", SEED)
    print("Epoki:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Epsilon:", EPSILON)

    # Dane
    train_loader, val_loader, _ = get_data_loaders(
        batch_size=BATCH_SIZE,
        seed=SEED
    )

    # Model
    model = CNN(num_classes=10).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = []

    best_val_robust_accuracy = 0.0

    models_dir = project_dir / "results" / "models"
    metrics_dir = project_dir / "results" / "metrics"

    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    model_path = (
        models_dir / "cnn_fgsm_adversarial.pth"
    )

    history_path = (
        metrics_dir / "fgsm_adversarial_training_history.json"
    )

    # ======================================
    # PĘTLA TRENINGOWA
    # ======================================

    for epoch in range(EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            # Generowanie przykładów adversarialnych.
            # Tryb eval zapobiega aktualizacji statystyk BN.
            model.eval()

            adversarial_images = fgsm_attack(
                model=model,
                images=images,
                labels=labels,
                epsilon=EPSILON,
                mean=mean,
                std=std
            )

            # Właściwy trening
            model.train()

            optimizer.zero_grad()

            outputs = model(adversarial_images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

        train_loss = running_loss / total
        train_accuracy = 100 * correct / total

        # Walidacja
        val_loss, val_clean_accuracy, val_robust_accuracy = (
            validate_model(
                model,
                val_loader,
                criterion
            )
        )

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.2f}% "
            f"Val Loss: {val_loss:.4f} "
            f"Val Clean Acc: {val_clean_accuracy:.2f}% "
            f"Val Robust Acc: {val_robust_accuracy:.2f}%"
        )

        history.append({
            "epoch": epoch + 1,
            "seed": SEED,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_clean_accuracy": val_clean_accuracy,
            "val_robust_accuracy": val_robust_accuracy
        })

        # Zapis najlepszego modelu
        if val_robust_accuracy > best_val_robust_accuracy:

            best_val_robust_accuracy = val_robust_accuracy

            torch.save(
                model.state_dict(),
                model_path
            )

    # Zapis historii
    with open(history_path, "w", encoding="utf-8") as file:

        json.dump(
            history,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n====================================")
    print("TRENING ZAKOŃCZONY")
    print("====================================")

    print(
        f"Najlepsza odporność walidacyjna: "
        f"{best_val_robust_accuracy:.2f}%"
    )

    print("Seed:", SEED)
    print("Model zapisany:", model_path)
    print("Historia zapisana:", history_path)


if __name__ == "__main__":
    train_adversarial()
