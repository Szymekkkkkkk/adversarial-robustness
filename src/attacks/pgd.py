import torch
import torch.nn.functional as F


def pgd_attack(
    model,
    images,
    labels,
    epsilon,
    alpha,
    steps,
    mean,
    std,
    random_start=True,
    generator=None
):
    """
    Untargeted PGD attack.

    epsilon - maksymalna perturbacja w skali pikseli [0, 1]
    alpha - wielkość pojedynczego kroku
    steps - liczba iteracji
    random_start - losowy punkt początkowy
    generator - opcjonalny generator PyTorch (najlepiej CPU) do kontroli losowości
    """

    original_images = images.clone().detach()

    # Konwersja parametrów normalizacji na tensory
    mean_tensor = torch.tensor(
        mean,
        dtype=images.dtype,
        device=images.device
    ).view(1, 3, 1, 1)

    std_tensor = torch.tensor(
        std,
        dtype=images.dtype,
        device=images.device
    ).view(1, 3, 1, 1)

    # Przeliczenie perturbacji na przestrzeń znormalizowanych danych
    epsilon_tensor = epsilon / std_tensor
    alpha_tensor = alpha / std_tensor

    # Granice prawidłowych wartości pikseli
    lower_bound = (0.0 - mean_tensor) / std_tensor
    upper_bound = (1.0 - mean_tensor) / std_tensor

    # Losowy punkt początkowy.
    # Losowanie na CPU pozwala używać jednego kontrolowanego generatora
    # również wtedy, gdy model działa na Apple MPS lub CUDA.
    if random_start:
        random_delta = torch.empty(
            original_images.shape,
            dtype=original_images.dtype,
            device="cpu"
        ).uniform_(
            -1.0,
            1.0,
            generator=generator
        ).to(original_images.device)

        delta = random_delta * epsilon_tensor

        adversarial_images = original_images + delta

        adversarial_images = torch.maximum(
            torch.minimum(adversarial_images, upper_bound),
            lower_bound
        )
    else:
        adversarial_images = original_images.clone()

    # Iteracyjne generowanie perturbacji
    for _ in range(steps):

        adversarial_images = (
            adversarial_images.detach().requires_grad_(True)
        )

        outputs = model(adversarial_images)

        loss = F.cross_entropy(outputs, labels)

        gradient = torch.autograd.grad(
            loss,
            adversarial_images
        )[0]

        # Aktualizacja obrazu
        adversarial_images = (
            adversarial_images.detach()
            + alpha_tensor * gradient.sign()
        )

        # Ograniczenie perturbacji względem oryginału
        delta = adversarial_images - original_images

        delta = torch.maximum(
            torch.minimum(delta, epsilon_tensor),
            -epsilon_tensor
        )

        adversarial_images = original_images + delta

        # Ograniczenie do prawidłowego zakresu pikseli
        adversarial_images = torch.maximum(
            torch.minimum(adversarial_images, upper_bound),
            lower_bound
        )

    return adversarial_images.detach()
