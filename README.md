# Adversarial Robustness — CNN Security Research

Projekt badawczo-programistyczny poświęcony analizie odporności konwolucyjnych sieci neuronowych (CNN) na ataki adversarialne. W ramach projektu zaimplementowano ataki FGSM i PGD, metody obrony Adversarial Training oraz aplikację webową umożliwiającą przeprowadzanie eksperymentów i analizowanie wyników.

## 1. Cel projektu

Celem projektu jest zbadanie wpływu celowo przygotowanych perturbacji na skuteczność klasyfikacji obrazów przez sieć neuronową oraz sprawdzenie, w jakim stopniu trening adversarialny może zwiększyć odporność modelu.

Badania przeprowadzono na zbiorze CIFAR-10, wykorzystując własną architekturę CNN zaimplementowaną w PyTorch.

Projekt obejmuje:
- przygotowanie i analizę zbioru CIFAR-10,
- implementację i trening konwolucyjnej sieci neuronowej,
- implementację ataków FGSM i PGD,
- przeprowadzenie treningu adversarialnego FGSM i PGD,
- porównanie odporności trzech modeli,
- przygotowanie backendu REST API,
- stworzenie interaktywnego interfejsu webowego,
- zapisywanie i analizowanie wyników eksperymentów.

## 2. Technologie

| Obszar | Technologie |
|---|---|
| Język programowania | Python 3 |
| Deep Learning | PyTorch, Torchvision |
| Analiza danych | NumPy, Pandas |
| Wizualizacja | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | React, TypeScript |
| Narzędzia frontendowe | Vite, Tailwind CSS |
| Wykresy | Recharts |
| Baza danych | SQLite |
| Środowisko obliczeniowe | Apple Silicon, MPS |
| Notebooki | Jupyter |

## 3. Architektura projektu

Projekt składa się z trzech głównych części:

- **Moduł ML** — trening CNN, implementacja ataków i metod obrony oraz ewaluacja.
- **Backend** — API odpowiedzialne za uruchamianie ataków, udostępnianie metryk i obsługę eksperymentów.
- **Frontend** — interfejs umożliwiający interakcję z modelami i prezentację wyników.

### Struktura katalogów

```text
adversarial-robustness/
│
├── data/
│   └── cifar-10-batches-py/
│
├── notebooks/
│   └── 01_dataset_analysis.ipynb
│
├── src/
│   ├── attacks/
│   │   ├── fgsm.py
│   │   └── pgd.py
│   │
│   ├── defenses/
│   │   ├── adversarial_training.py
│   │   └── pgd_adversarial_training.py
│   │
│   ├── evaluation/
│   ├── models/
│   │   └── cnn.py
│   ├── utils/
│   └── train.py
│
├── backend/
│   └── app/
│       ├── main.py
│       ├── schemas/
│       └── services/
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── results/
│   ├── figures/
│   ├── metrics/
│   └── models/
│
├── reports/
│   └── experimental_results.md
│
├── requirements.txt
└── README.md
```

## 4. Model CNN

Zaimplementowano własną konwolucyjną sieć neuronową przeznaczoną do klasyfikacji obrazów CIFAR-10.

Architektura obejmuje:
- warstwy konwolucyjne,
- Batch Normalization,
- funkcję aktywacji ReLU,
- Max Pooling,
- warstwy w pełni połączone,
- Dropout.

Model bazowy trenowano przez 15 epok z wykorzystaniem optymalizatora Adam i funkcji straty CrossEntropyLoss.

**Wynik modelu bazowego:**
- Validation Accuracy: 79,18%.
- Test Accuracy: 78,19%.

## 5. Ataki adversarialne

### FGSM — Fast Gradient Sign Method

Atak wykorzystuje gradient funkcji straty względem obrazu wejściowego, aby wygenerować perturbację zmieniającą przewidywanie modelu.

\[
x_{adv}=x+\epsilon\cdot sign(\nabla_x J(\theta,x,y))
\]

### PGD — Projected Gradient Descent

Atak iteracyjnie aktualizuje obraz, wykorzystując gradient funkcji straty. Po każdym kroku perturbacja jest ograniczana do dozwolonego obszaru określonego przez epsilon.

W eksperymentach zastosowano:
- 10 kroków PGD,
- random start,
- alpha = epsilon / 4,
- epsilon: 0,01; 0,02; 0,04; 0,08.

## 6. Metody obrony

W projekcie zaimplementowano dwie metody Adversarial Training:

**FGSM Adversarial Training**
- generowanie przykładów adversarialnych metodą FGSM podczas treningu,
- epsilon = 0,01,
- 15 epok treningowych.

**PGD Adversarial Training**
- generowanie przykładów adversarialnych metodą PGD,
- epsilon = 0,01,
- alpha = 0,0025,
- 10 kroków,
- random start,
- 15 epok treningowych.

Checkpointy wybierano na podstawie odporności walidacyjnej, a nie wyników zbioru testowego.

## 7. Wyniki eksperymentów

Końcowe porównanie obejmuje trzy modele, dwa rodzaje ataków i cztery wartości epsilon — łącznie 24 konfiguracje eksperymentalne.

### Porównanie modeli

| Model | Clean Accuracy | Średnia Robust Accuracy | Średni ASR |
|---|---:|---:|---:|
| Baseline | 78,19% | 2,71% | 96,54% |
| FGSM Defense | 73,20% | 28,16% | 61,53% |
| PGD Defense | 72,28% | 27,70% | 61,68% |

Średnie Robust Accuracy i ASR obliczono na podstawie ośmiu konfiguracji: dwóch ataków i czterech wartości epsilon.

### Odporność na FGSM

| Epsilon | Baseline | FGSM Defense | PGD Defense |
|---|---:|---:|---:|
| 0,01 | 13,04% | 56,17% | 55,49% |
| 0,02 | 3,95% | 41,48% | 40,61% |
| 0,04 | 1,05% | 21,42% | 20,72% |
| 0,08 | 0,36% | 5,64% | 5,15% |

### Odporność na PGD

| Epsilon | Baseline | FGSM Defense | PGD Defense |
|---|---:|---:|---:|
| 0,01 | 3,88% | 54,53% | 53,89% |
| 0,02 | 0,04% | 35,58% | 35,36% |
| 0,04 | 0,00% | 10,09% | 10,11% |
| 0,08 | 0,00% | 0,36% | 0,23% |

### Wnioski

Obie metody Adversarial Training znacząco zwiększyły odporność modelu na badane ataki.

FGSM Defense uzyskał nieznacznie lepsze wyniki od PGD Defense w większości badanych konfiguracji. Jednocześnie oba modele obronne osiągnęły niższą dokładność na czystych danych niż model bazowy.

Wyniki pokazują kompromis pomiędzy dokładnością klasyfikacji na czystych danych a odpornością na perturbacje adversarialne.

Szczegółowy opis metodologii, konfiguracji i wyników znajduje się w pliku `reports/experimental_results.md`.

## 8. Aplikacja webowa

Do obsługi eksperymentów przygotowano aplikację składającą się z backendu FastAPI i interfejsu React.

### Funkcjonalności

- **Overview** — podsumowanie projektu i najważniejsze metryki.
- **Models** — prezentacja i porównanie modeli.
- **Attacks Lab** — konfiguracja i uruchamianie ataków FGSM oraz PGD.
- **Defense & Training** — analiza historii treningu modeli.
- **Evaluation** — wykresy i tabela wyników 24 konfiguracji.
- **Experiments** — historia eksperymentów zapisywana w SQLite.
- **Settings** — informacje o środowisku, urządzeniu obliczeniowym, modelach i danych.

### Backend API

Najważniejsze endpointy:

| Metoda | Endpoint | Funkcja |
|---|---|---|
| GET | `/api/health` | Stan backendu |
| GET | `/api/metrics` | Metryki eksperymentów |
| GET | `/api/training-history` | Historie treningu |
| GET | `/api/settings` | Informacje o środowisku |
| GET | `/api/experiments` | Historia eksperymentów |
| DELETE | `/api/experiments/{experiment_id}` | Usuwanie eksperymentu |
| POST | `/api/attacks/run` | Uruchamianie ataku |

Wyniki uruchamianych eksperymentów mogą być zapisywane w bazie SQLite wraz z parametrami i ziarnem losowości.

## 9. Instalacja i uruchomienie

### Wymagania

- Python 3.
- Node.js i npm.
- Zainstalowane zależności Python i frontendowe.
- Zbiór danych CIFAR-10.
- Dostępne pliki wytrenowanych modeli.

### Backend

W głównym katalogu projektu utwórz i aktywuj środowisko wirtualne:

```bash
python -m venv .venv
source .venv/bin/activate
```

Zainstaluj zależności:

```bash
pip install -r requirements.txt
```

Uruchom backend:

```bash
uvicorn backend.app.main:app --reload
```

Dokumentacja API dostępna jest pod adresem:

`http://127.0.0.1:8000/docs`

### Frontend

W drugim terminalu:

```bash
cd frontend
npm install
npm run dev
```

Aplikacja frontendowa będzie dostępna pod adresem:

`http://localhost:5173`

### Kontrola frontendu

```bash
npm run lint
npm run build
```

## 10. Reprodukowalność eksperymentów

W projekcie zastosowano wspólną konfigurację ziarna losowości `SEED = 42`.

Ziarno wykorzystywane jest między innymi podczas:
- podziału danych na zbiory treningowy i walidacyjny,
- inicjalizacji modeli,
- treningu,
- generowania losowego startu PGD.

W treningu PGD zastosowano osobne generatory dla danych treningowych i walidacyjnych.

Należy pamiętać, że ustalenie seeda nie gwarantuje identycznych wyników bit po bicie w każdym środowisku obliczeniowym. Operacje na Apple MPS mogą podlegać ograniczeniom deterministyczności.

## 11. Ograniczenia projektu

- Badania przeprowadzono na jednym zbiorze danych — CIFAR-10.
- Wykorzystano jedną architekturę CNN.
- Trening modeli trwał 15 epok.
- Zastosowano ograniczony zestaw konfiguracji ataków.
- Nie wykonano wielu niezależnych treningów dla różnych ziaren losowości.
- Metody obrony nie eliminują całkowicie podatności na silniejsze perturbacje.

## 12. Autorstwo i charakter projektu

Projekt realizowany jest w ramach pracy akademickiej i ma charakter badawczo-programistyczny.

Podczas realizacji wykorzystywano materiały dydaktyczne, dokumentację techniczną, wiedzę zdobytą na studiach oraz narzędzia AI jako wsparcie w nauce, analizie i rozwoju implementacji.

Istotnym elementem projektu było samodzielne opracowanie, implementowanie, testowanie i analizowanie poszczególnych elementów systemu.

---

**Nazwa projektu:** Adversarial Robustness

**Główne technologie:** PyTorch, FastAPI, React, TypeScript, SQLite

**Zbiór danych:** CIFAR-10
