
import torch
import torchvision
import numpy as np
import pandas as pd
import matplotlib

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("\nWybrane urządzenie:", device)

x = torch.rand(3, 3).to(device)
print("Test obliczeń:")
print(x @ x.T)

print("\nŚrodowisko działa poprawnie!")
