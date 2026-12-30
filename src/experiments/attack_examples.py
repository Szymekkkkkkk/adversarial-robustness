"""Rysunek: oryginał, perturbacja PGD i obraz po ataku dla modelu bazowego."""

import matplotlib.pyplot as plt
import torch

from src.experiments.common import (
    MEAN, PROJECT_DIR, STD, load_tensors, make_adversarial, make_generator, new_model
)

CLASSES = ["airplane", "automobile", "bird", "cat", "deer",
           "dog", "frog", "horse", "ship", "truck"]


def main(epsilon=0.02, columns=5):
    images, labels = load_tensors(train=False)
    x, y = images[:200], labels[:200]
    model = new_model()
    model.load_state_dict(torch.load(
        PROJECT_DIR / "results/models/cnn_baseline_validated.pth",
        map_location="cpu", weights_only=True))
    model.eval()
    adversarial = make_adversarial(model, x, y, "pgd", epsilon, make_generator())
    with torch.no_grad():
        before, after = model(x).softmax(1), model(adversarial).softmax(1)

    # Pierwsze poprawnie sklasyfikowane obrazy z różnych klas.
    chosen, seen = [], set()
    for i in range(len(y)):
        if before[i].argmax() == y[i] and int(y[i]) not in seen:
            chosen.append(i)
            seen.add(int(y[i]))
        if len(chosen) == columns:
            break

    mean, std = torch.tensor(MEAN).view(3, 1, 1), torch.tensor(STD).view(3, 1, 1)
    fig, axes = plt.subplots(3, columns, figsize=(11, 7.4))
    for column, i in enumerate(chosen):
        clean = (x[i].cpu() * std + mean).clamp(0, 1)
        attacked = (adversarial[i].cpu() * std + mean).clamp(0, 1)
        noise = (attacked - clean) / (2 * epsilon) + 0.5
        for row, picture in enumerate((clean, noise.clamp(0, 1), attacked)):
            axes[row, column].imshow(picture.permute(1, 2, 0))
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
        for row, p in ((0, before[i]), (2, after[i])):
            axes[row, column].set_title(
                f"{CLASSES[int(p.argmax())]} ({100 * p.max():.0f}%)", fontsize=10)
    for row, text in enumerate(("Oryginał", "Perturbacja\n(wzmocniona)", "Po ataku PGD")):
        axes[row, 0].set_ylabel(text, fontsize=11)
    fig.tight_layout()
    fig.savefig(PROJECT_DIR / "results/figures/attack_examples.png", dpi=200)


if __name__ == "__main__":
    main()
