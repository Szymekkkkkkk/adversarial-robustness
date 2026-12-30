
import torch
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from src.models.cnn import CNN
from src.utils.data_loader import get_data_loaders
from src.attacks.pgd import pgd_attack
from src.utils.reproducibility import make_generator


# Wybór urządzenia
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


# Statystyki CIFAR-10
mean = torch.tensor(
    [0.4914, 0.4822, 0.4465],
    device=device
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.2470, 0.2435, 0.2616],
    device=device
).view(1, 3, 1, 1)


def evaluate_pgd():

    project_dir = Path(__file__).resolve().parents[2]

    _, _, test_loader = get_data_loaders()

    # Wczytanie modelu bazowego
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

    # Parametry eksperymentu
    epsilons = [0.0, 0.01, 0.02, 0.04, 0.08]

    STEPS = 10

    results = []

    for epsilon in epsilons:

        alpha = epsilon / 4

        # Ten sam seed co w evaluate_defense.py, aby wyniki były zgodne.
        generator = make_generator()

        correct_clean = 0
        correct_adversarial = 0
        attack_success = 0
        total = 0

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            # Predykcja oryginalnych obrazów
            with torch.no_grad():

                clean_outputs = model(images)

                clean_predictions = clean_outputs.argmax(dim=1)

            clean_mask = clean_predictions.eq(labels)

            # Generowanie obrazów adversarialnych
            adversarial_images = pgd_attack(
                model=model,
                images=images,
                labels=labels,
                epsilon=epsilon,
                alpha=alpha,
                steps=STEPS,
                mean=mean,
                std=std,
                random_start=True,
                generator=generator
            )

            # Ocena zmodyfikowanych obrazów
            with torch.no_grad():

                adversarial_outputs = model(
                    adversarial_images
                )

                adversarial_predictions = (
                    adversarial_outputs.argmax(dim=1)
                )

            correct_clean += clean_mask.sum().item()

            correct_adversarial += (
                adversarial_predictions.eq(labels)
            ).sum().item()

            attack_success += (
                clean_mask &
                adversarial_predictions.ne(labels)
            ).sum().item()

            total += labels.size(0)

        # Obliczenie metryk
        clean_accuracy = (
            100 * correct_clean / total
        )

        robust_accuracy = (
            100 * correct_adversarial / total
        )

        attack_success_rate = (
            100 * attack_success / correct_clean
            if correct_clean > 0 else 0
        )

        results.append({
            "epsilon": epsilon,
            "alpha": alpha,
            "steps": STEPS,
            "clean_accuracy": clean_accuracy,
            "robust_accuracy": robust_accuracy,
            "attack_success_rate": attack_success_rate
        })

        print(
            f"Epsilon: {epsilon:.3f} | "
            f"Alpha: {alpha:.4f} | "
            f"Steps: {STEPS} | "
            f"Clean Accuracy: {clean_accuracy:.2f}% | "
            f"Robust Accuracy: {robust_accuracy:.2f}% | "
            f"ASR: {attack_success_rate:.2f}%"
        )

    # Zapis wyników
    results_df = pd.DataFrame(results)

    metrics_dir = project_dir / "results" / "metrics"
    figures_dir = project_dir / "results" / "figures"

    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        metrics_dir / "pgd_results.csv",
        index=False
    )

    # Wizualizacja
    plt.figure(figsize=(10, 6))

    plt.plot(
        results_df["epsilon"],
        results_df["robust_accuracy"],
        marker="o",
        label="Robust Accuracy"
    )

    plt.plot(
        results_df["epsilon"],
        results_df["attack_success_rate"],
        marker="s",
        label="Attack Success Rate"
    )

    plt.xlabel("Epsilon")
    plt.ylabel("Wynik (%)")

    plt.title("Wpływ ataku PGD na skuteczność CNN")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        figures_dir / "pgd_analysis.png",
        dpi=300
    )

    plt.show()

    print("\nEksperyment PGD zakończony.")
    print("Wyniki zapisane w pgd_results.csv")


if __name__ == "__main__":
    evaluate_pgd()
