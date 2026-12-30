"""Pojedynczy trening do badania epsilon i powtórzeń z różnymi seedami.

    python -m src.experiments.train_study --method pgd --epsilon 0.01 --seed 43

method: none (model bazowy), fgsm lub pgd (trening adversarialny).
Procedura jest taka sama jak w src/train.py i src/defenses/: 15 epok, Adam,
checkpoint z najlepszą (odporną) dokładnością walidacyjną.
"""

import argparse
import json

import torch

from src.experiments.common import (
    EPSILONS, METRICS_DIR, STUDY_MODELS_DIR, accuracy, autocast, load_tensors,
    make_generator, new_model, set_seed, train_epoch, train_val_indices
)


def run(method, epsilon, seed, epochs=15, learning_rate=0.001,
        batch_size=128, dropout=0.3, tag=""):
    if method == "none":
        epsilon = 0.0
    name = f"{method}_eps{epsilon}_seed{seed}{tag}"
    runs_dir = METRICS_DIR / "studies"
    output = runs_dir / f"{name}.json"
    if output.exists():
        print(name, "- już policzone")
        return
    runs_dir.mkdir(parents=True, exist_ok=True)
    STUDY_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    images, labels = load_tensors(train=True)
    train_idx, val_idx = train_val_indices()
    val_x, val_y = images[val_idx], labels[val_idx]

    set_seed(seed)
    model = new_model(dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    shuffle, train_attack, val_attack = (make_generator(seed + i) for i in (1, 2, 3))

    best, history = -1.0, []
    checkpoint = STUDY_MODELS_DIR / f"{name}.pth"
    for epoch in range(1, epochs + 1):
        loss, train_acc = train_epoch(
            model, optimizer, images, labels, train_idx, batch_size,
            shuffle, method, epsilon, train_attack
        )
        with autocast():
            clean = accuracy(model, val_x, val_y)
            robust = clean if method == "none" else accuracy(
                model, val_x, val_y, method, epsilon, val_attack)
        history.append({
            "epoch": epoch, "train_loss": loss, "train_accuracy": train_acc,
            "val_clean_accuracy": clean, "val_robust_accuracy": robust,
        })
        print(name, epoch, f"loss {loss:.3f} clean {clean:.2f} robust {robust:.2f}",
              flush=True)
        if robust > best:
            best = robust
            torch.save(model.state_dict(), checkpoint)

    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True))

    def evaluate(x, y):
        result = {"clean": accuracy(model, x, y)}
        for attack in ("fgsm", "pgd"):
            for eps in EPSILONS:
                result[f"{attack}_{eps}"] = accuracy(
                    model, x, y, attack, eps, make_generator(42))
        return result

    result = {
        "method": method, "train_epsilon": epsilon, "seed": seed,
        "learning_rate": learning_rate, "batch_size": batch_size,
        "dropout": dropout, "epochs": epochs, "best_validation": best,
        "history": history,
        "validation": evaluate(val_x, val_y),
        "test": evaluate(*load_tensors(train=False)),
    }
    output.write_text(json.dumps(result, indent=2))
    print(name, "gotowe", result["test"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["none", "fgsm", "pgd"], required=True)
    parser.add_argument("--epsilon", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--tag", default="")
    a = parser.parse_args()
    run(a.method, a.epsilon, a.seed, a.epochs, a.learning_rate,
        a.batch_size, a.dropout, a.tag)
