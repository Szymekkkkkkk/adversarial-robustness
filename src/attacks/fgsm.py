
import torch
import torch.nn.functional as F


def fgsm_attack(
    model,
    images,
    labels,
    epsilon,
    mean,
    std
):
    """
    Untargeted FGSM attack.

    Epsilon jest określany w skali pikseli [0, 1].
    Obrazy wejściowe są wcześniej znormalizowane.
    """

    images = images.clone().detach()
    images.requires_grad = True

    # Predykcja modelu
    outputs = model(images)

    # Funkcja straty
    loss = F.cross_entropy(outputs, labels)

    # Gradient względem obrazu wejściowego
    gradient = torch.autograd.grad(
        loss,
        images
    )[0]

    # Przeliczenie epsilon na skalę znormalizowanych danych
    epsilon_tensor = epsilon / std

    # Granice odpowiadające pikselom 0 i 1
    lower_bound = (0.0 - mean) / std
    upper_bound = (1.0 - mean) / std

    # Generowanie przykładu adversarialnego
    perturbed_images = (
        images + epsilon_tensor * gradient.sign()
    )

    # Zachowanie poprawnego zakresu pikseli
    perturbed_images = torch.maximum(
        torch.minimum(perturbed_images, upper_bound),
        lower_bound
    )

    return perturbed_images.detach()
