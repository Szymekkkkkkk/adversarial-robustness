
import torch

from src.models.cnn import CNN


# Wybór urządzenia
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


# Inicjalizacja modelu
model = CNN(num_classes=10).to(device)

# Przykładowe dane wejściowe
dummy_input = torch.randn(4, 3, 32, 32).to(device)

# Test przejścia przez sieć
model.eval()

with torch.no_grad():
    output = model(dummy_input)

print("Urządzenie:", device)
print("Kształt wejściowy:", dummy_input.shape)
print("Kształt wyjściowy:", output.shape)

# Liczba parametrów modelu
total_params = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print("Liczba parametrów:", total_params)

print("\nModel CNN działa poprawnie!")
