import torch
import pandas as pd

from pathlib import Path

from src.models.cnn import CNN
from src.utils.data_loader import get_data_loaders
from src.utils.reproducibility import DEFAULT_SEED, make_generator, set_seed
from src.attacks.fgsm import fgsm_attack
from src.attacks.pgd import pgd_attack


if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


SEED = DEFAULT_SEED
PGD_STEPS = 10

mean = torch.tensor(
    [0.4914, 0.4822, 0.4465],
    device=device
).view(1, 3, 1, 1)

std = torch.tensor(
    [0.2470, 0.2435, 0.2616],
    device=device
).view(1, 3, 1, 1)


def load_model(path, project_dir):
    model = CNN(num_classes=10).to(device)
    model_path = project_dir / "results" / "models" / path

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
            weights_only=True
        )
    )

    model.eval()
    return model


def evaluate(model, loader, attack, epsilon, seed=SEED):
    correct_clean = 0
    correct_adv = 0
    successful_attacks = 0
    total = 0

    # Każde wywołanie ewaluacji PGD rozpoczyna od tego samego seeda.
    # Dzięki temu modele są porównywane przy kontrolowanym losowym starcie.
    generator = make_generator(seed) if attack == "PGD" else None

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        with torch.no_grad():
            clean_predictions = model(images).argmax(dim=1)

        if attack == "FGSM":
            adversarial_images = fgsm_attack(
                model=model,
                images=images,
                labels=labels,
                epsilon=epsilon,
                mean=mean,
                std=std
            )

        elif attack == "PGD":
            adversarial_images = pgd_attack(
                model=model,
                images=images,
                labels=labels,
                epsilon=epsilon,
                alpha=epsilon / 4,
                steps=PGD_STEPS,
                mean=mean,
                std=std,
                random_start=True,
                generator=generator
            )

        else:
            raise ValueError(
                f"Nieznany typ ataku: {attack}. Dozwolone: FGSM, PGD."
            )

        with torch.no_grad():
            predictions = model(adversarial_images).argmax(dim=1)

        clean_mask = clean_predictions.eq(labels)
        correct_clean += clean_mask.sum().item()
        correct_adv += predictions.eq(labels).sum().item()
        successful_attacks += (
            clean_mask & predictions.ne(labels)
        ).sum().item()
        total += labels.size(0)

    clean_accuracy = 100 * correct_clean / total
    robust_accuracy = 100 * correct_adv / total
    asr = (
        100 * successful_attacks / correct_clean
        if correct_clean > 0 else 0
    )

    return clean_accuracy, robust_accuracy, asr


def main():
    project_dir = Path(__file__).resolve().parents[2]

    # Ustawienie globalnych generatorów przed ewaluacją.
    set_seed(SEED)

    _, _, test_loader = get_data_loaders()

    models = {
        "Baseline": "cnn_baseline_validated.pth",
        "FGSM Defense": "cnn_fgsm_adversarial.pth",
        "PGD Defense": "cnn_pgd_adversarial.pth"
    }

    epsilons = [0.01, 0.02, 0.04, 0.08]
    results = []

    for model_name, model_file in models.items():
        print(f"\nMODEL: {model_name}")
        model = load_model(model_file, project_dir)

        for attack in ["FGSM", "PGD"]:
            for epsilon in epsilons:
                clean, robust, asr = evaluate(
                    model,
                    test_loader,
                    attack,
                    epsilon,
                    seed=SEED
                )

                print(
                    f"{attack} | Epsilon: {epsilon:.2f} | "
                    f"Clean: {clean:.2f}% | "
                    f"Robust: {robust:.2f}% | "
                    f"ASR: {asr:.2f}%"
                )

                results.append({
                    "model": model_name,
                    "attack": attack,
                    "epsilon": epsilon,
                    "clean_accuracy": clean,
                    "robust_accuracy": robust,
                    "attack_success_rate": asr,
                    "seed": SEED,
                    "pgd_steps": PGD_STEPS if attack == "PGD" else None
                })

    results_df = pd.DataFrame(results)
    output_path = (
        project_dir / "results" / "metrics"
        / "defense_comparison.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)

    print("\nPorównanie zakończone!")
    print("Wyniki zapisane:", output_path)


if __name__ == "__main__":
    main()
