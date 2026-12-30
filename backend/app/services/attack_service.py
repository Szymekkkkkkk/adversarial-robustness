import base64
import io
import time
from functools import lru_cache
from pathlib import Path

import torch
from PIL import Image

from src.attacks.fgsm import fgsm_attack
from src.attacks.pgd import pgd_attack
from src.models.cnn import CNN
from src.utils.data_loader import get_data_loaders
from src.utils.reproducibility import make_generator


PROJECT_DIR = Path(__file__).resolve().parents[3]
MODEL_FILES = {
    "baseline": "cnn_baseline_validated.pth",
    "fgsm_defense": "cnn_fgsm_adversarial.pth",
    "pgd_defense": "cnn_pgd_adversarial.pth",
}
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
CIFAR_MEAN = [0.4914, 0.4822, 0.4465]
CIFAR_STD = [0.2470, 0.2435, 0.2616]


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = get_device()


@lru_cache(maxsize=1)
def get_test_loader():
    _, _, test_loader = get_data_loaders(batch_size=128)
    return test_loader


@lru_cache(maxsize=3)
def load_model(model_key: str):
    if model_key not in MODEL_FILES:
        raise ValueError(f"Nieznany model: {model_key}")

    model_path = PROJECT_DIR / "results" / "models" / MODEL_FILES[model_key]
    if not model_path.is_file():
        raise FileNotFoundError(f"Nie znaleziono wag modelu: {model_path}")

    model = CNN(num_classes=10).to(DEVICE)
    state_dict = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.eval()
    return model


def tensor_to_data_url(image_tensor):
    """Convert a normalized CIFAR tensor to a PNG data URL."""
    mean = torch.tensor(CIFAR_MEAN, dtype=image_tensor.dtype).view(3, 1, 1)
    std = torch.tensor(CIFAR_STD, dtype=image_tensor.dtype).view(3, 1, 1)

    image = image_tensor.detach().cpu() * std + mean
    image = image.clamp(0, 1)
    image = (image.permute(1, 2, 0).numpy() * 255).round().astype("uint8")

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def select_example(clean_predictions, adversarial_predictions, labels):
    """Wybierz z partii próbkę do pokazania i zwróć (priorytet, indeks).

    Priorytet 2: atak oszukał model, 1: model był poprawny i oparł się
    atakowi, 0: model mylił się już na czystym obrazie.
    """
    clean_correct = clean_predictions.eq(labels)
    fooled = clean_correct & adversarial_predictions.ne(labels)
    priorities = clean_correct.int() + fooled.int()
    priority = int(priorities.max().item())
    index = int(priorities.eq(priority).nonzero()[0].item())
    return priority, index


def run_attack(request):
    model = load_model(request.model)
    test_loader = get_test_loader()

    mean = torch.tensor(
        CIFAR_MEAN, dtype=torch.float32, device=DEVICE
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        CIFAR_STD, dtype=torch.float32, device=DEVICE
    ).view(1, 3, 1, 1)

    clean_correct = 0
    adversarial_correct = 0
    successful_attacks = 0
    processed = 0
    example = None
    example_priority = -1
    # Każde uruchomienie PGD otrzymuje własny generator oparty na seedzie żądania.
    pgd_generator = make_generator(request.seed)
    start_time = time.perf_counter()

    for images, labels in test_loader:
        remaining = request.sample_count - processed
        if remaining <= 0:
            break

        images = images[:remaining].to(DEVICE)
        labels = labels[:remaining].to(DEVICE)

        with torch.no_grad():
            clean_outputs = model(images)
            clean_predictions = clean_outputs.argmax(dim=1)

        clean_mask = clean_predictions.eq(labels)

        # The attack implementations need gradients, so do not wrap this
        # section in torch.no_grad().
        with torch.enable_grad():
            if request.attack == "FGSM":
                adversarial_images = fgsm_attack(
                    model, images, labels, request.epsilon, mean, std
                )
            else:
                alpha = request.alpha
                if alpha is None:
                    alpha = request.epsilon / 4

                adversarial_images = pgd_attack(
                    model=model,
                    images=images,
                    labels=labels,
                    epsilon=request.epsilon,
                    alpha=alpha,
                    steps=request.steps,
                    mean=CIFAR_MEAN,
                    std=CIFAR_STD,
                    random_start=request.random_start,
                    generator=pgd_generator,
                )

        with torch.no_grad():
            adversarial_outputs = model(adversarial_images)
            adversarial_predictions = adversarial_outputs.argmax(dim=1)

        clean_correct += clean_mask.sum().item()
        adversarial_correct += adversarial_predictions.eq(labels).sum().item()
        successful_attacks += (
            clean_mask & adversarial_predictions.ne(labels)
        ).sum().item()

        priority, index = select_example(
            clean_predictions, adversarial_predictions, labels
        )
        # Zostaje pierwsza próbka o najwyższym priorytecie.
        if priority > example_priority:
            example_priority = priority
            example = {
                "true_label": CLASS_NAMES[labels[index].item()],
                "clean_prediction": CLASS_NAMES[clean_predictions[index].item()],
                "adversarial_prediction": CLASS_NAMES[
                    adversarial_predictions[index].item()
                ],
                "clean_image": tensor_to_data_url(images[index]),
                "adversarial_image": tensor_to_data_url(adversarial_images[index]),
                "attack_successful": priority == 2,
            }

        processed += labels.size(0)

    elapsed_seconds = time.perf_counter() - start_time
    if processed == 0:
        raise ValueError("Nie udało się pobrać próbek z CIFAR-10.")

    clean_accuracy = 100.0 * clean_correct / processed
    robust_accuracy = 100.0 * adversarial_correct / processed
    attack_success_rate = (
        100.0 * successful_attacks / clean_correct if clean_correct else 0.0
    )

    return {
        "status": "success",
        "model": request.model,
        "attack": request.attack,
        "dataset": "CIFAR-10",
        "device": str(DEVICE),
        "epsilon": request.epsilon,
        "seed": request.seed,
        "alpha": (
            request.alpha if request.alpha is not None
            else (request.epsilon / 4 if request.attack == "PGD" else None)
        ),
        "steps": request.steps if request.attack == "PGD" else 1,
        "random_start": request.random_start if request.attack == "PGD" else None,
        "samples_evaluated": processed,
        "clean_accuracy": round(clean_accuracy, 2),
        "robust_accuracy": round(robust_accuracy, 2),
        "attack_success_rate": round(attack_success_rate, 2),
        "clean_correct": clean_correct,
        "successful_attacks": successful_attacks,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "example": example,
        "metric_definition": (
            "ASR = liczba poprawnie sklasyfikowanych obrazów przed atakiem, "
            "które zostały błędnie sklasyfikowane po ataku / liczba obrazów "
            "poprawnie sklasyfikowanych przed atakiem."
        ),
    }
