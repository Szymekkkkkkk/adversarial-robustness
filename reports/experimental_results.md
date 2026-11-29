# Wyniki eksperymentów

## 1. Cel badań

Celem przeprowadzonych eksperymentów jest zbadanie odporności konwolucyjnej sieci neuronowej (CNN) na ataki adversarialne. Badania realizowane są z wykorzystaniem zbioru CIFAR-10.

W pierwszej kolejności wytrenowano model bazowy, który stanowi punkt odniesienia dla kolejnych eksperymentów. Następnie przeprowadzono ocenę jakości klasyfikacji oraz zbadano wpływ ataku FGSM (Fast Gradient Sign Method) na skuteczność modelu.

Wszystkie wyniki są zapisywane w katalogu `results/metrics/`, natomiast wygenerowane wykresy w `results/figures/`.

---

## 2. Eksperyment bazowy CNN

### 2.1. Konfiguracja eksperymentu

Przed rozpoczęciem badań nad atakami adversarialnymi przygotowano i wytrenowano własną konwolucyjną sieć neuronową CNN.

Wykorzystano zbiór CIFAR-10 zawierający obrazy należące do 10 kategorii.

Dane podzielono na trzy części:

| Zbiór | Liczba obrazów |
|---|---:|
| Treningowy (Train) | 45 000 |
| Walidacyjny (Validation) | 5 000 |
| Testowy (Test) | 10 000 |
| **Łącznie** | **60 000** |

Podstawowe parametry treningu:

| Parametr | Wartość |
|---|---|
| Liczba epok | 15 |
| Batch size | 128 |
| Learning rate | 0.001 |
| Optymalizator | Adam |
| Funkcja straty | CrossEntropyLoss |
| Urządzenie obliczeniowe | Apple MPS |

Do wyboru najlepszego modelu wykorzystano dokładność na zbiorze walidacyjnym. Końcową ocenę przeprowadzono na niezależnym zbiorze testowym.

### 2.2. Wyniki treningu

Po zakończeniu treningu uzyskano następujące wyniki:

| Metryka | Wynik |
|---|---:|
| Najlepsza Validation Accuracy | 79,18% |
| Test Accuracy | 78,19% |

Najlepszy model został zapisany w pliku:

`results/models/cnn_baseline_validated.pth`

Historia treningu została zapisana w:

`results/metrics/training_history_validated.json`

Końcowe wyniki testowe zapisano w:

`results/metrics/final_test_results.json`

### 2.3. Wnioski z treningu

Uzyskana dokładność testowa na poziomie 78,19% stanowi punkt odniesienia dla dalszych eksperymentów.

Model osiągnął zbliżone wyniki na zbiorze walidacyjnym i testowym. Różnica między najlepszą dokładnością walidacyjną a testową wyniosła 0,99 punktu procentowego.

Wytrenowany model wykorzystano w kolejnych badaniach nad podatnością sieci neuronowych na przykłady adversarialne.

---

## 3. Szczegółowa ocena klasyfikacji modelu bazowego

### 3.1. Cel oceny

Po zakończeniu treningu przeprowadzono szczegółową ocenę jakości klasyfikacji modelu CNN.

Wykorzystano zbiór testowy CIFAR-10 obejmujący 10 000 obrazów.

Do oceny zastosowano następujące metryki:

- **Precision** – określa, jaka część obrazów przypisanych do danej klasy została sklasyfikowana poprawnie.
- **Recall** – określa, jaka część rzeczywistych obrazów danej klasy została poprawnie rozpoznana.
- **F1-score** – średnia harmoniczna wartości Precision i Recall.
- **Accuracy** – ogólna dokładność klasyfikacji.

### 3.2. Wyniki klasyfikacji

Uzyskano następujące wyniki dla poszczególnych klas:

| Klasa | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Airplane | 0,76 | 0,85 | 0,81 |
| Automobile | 0,88 | 0,89 | 0,89 |
| Bird | 0,68 | 0,72 | 0,70 |
| Cat | 0,68 | 0,51 | 0,58 |
| Deer | 0,77 | 0,74 | 0,75 |
| Dog | 0,66 | 0,76 | 0,70 |
| Frog | 0,90 | 0,76 | 0,82 |
| Horse | 0,77 | 0,86 | 0,81 |
| Ship | 0,89 | 0,88 | 0,88 |
| Truck | 0,84 | 0,86 | 0,85 |

Ogólna dokładność klasyfikacji wyniosła 78,19%.

Raport klasyfikacji zapisano w pliku:

`results/metrics/classification_report.csv`

### 3.3. Analiza wyników

Najlepsze wyniki F1-score uzyskano dla klas:

- Automobile – 0,89.
- Ship – 0,88.
- Truck – 0,85.

Największe trudności model wykazał podczas klasyfikacji obrazów przedstawiających koty.

Dla klasy Cat uzyskano Recall na poziomie 0,51 oraz F1-score wynoszący 0,58.

Oznacza to, że model rozpoznawał poprawnie około 51% rzeczywistych obrazów kotów.

Wyniki wskazują, że jakość klasyfikacji zależy od kategorii obrazu. Ta obserwacja jest istotna przy dalszym badaniu odporności modelu na ataki adversarialne.

### 3.4. Macierz pomyłek

W ramach oceny modelu wygenerowano macierz pomyłek (Confusion Matrix), która przedstawia zależności pomiędzy rzeczywistymi i przewidywanymi klasami obrazów.

Wizualizacja została zapisana w:

`results/figures/confusion_matrix_baseline.png`

---

## 4. Eksperyment FGSM – Fast Gradient Sign Method

### 4.1. Cel eksperymentu

Kolejnym etapem badań było sprawdzenie podatności wytrenowanej sieci CNN na atak adversarialny FGSM (Fast Gradient Sign Method).

FGSM jest metodą generowania przykładów adversarialnych poprzez wykorzystanie gradientu funkcji straty względem obrazu wejściowego.

Atak polega na wprowadzeniu perturbacji do oryginalnego obrazu w kierunku wyznaczonym przez znak gradientu.

Wykorzystany wzór:

x_adv = x + ε · sign(∇x J(θ, x, y))

Gdzie:

- x – oryginalny obraz.
- x_adv – obraz po modyfikacji adversarialnej.
- ε – parametr określający siłę perturbacji.
- J – funkcja straty.
- ∇x J – gradient funkcji straty względem obrazu wejściowego.
- sign – funkcja zwracająca znak poszczególnych wartości gradientu.

W eksperymencie zastosowano atak nietargetowany (untargeted attack).

### 4.2. Konfiguracja eksperymentu

Do przeprowadzenia eksperymentu wykorzystano wcześniej wytrenowany model CNN zapisany w pliku:

`results/models/cnn_baseline_validated.pth`

Badanie przeprowadzono na zbiorze testowym CIFAR-10 obejmującym 10 000 obrazów.

Zastosowano następujące wartości parametru epsilon:

| Epsilon | Opis |
|---:|---|
| 0,00 | Brak perturbacji |
| 0,01 | Niewielka perturbacja |
| 0,02 | Większa perturbacja |
| 0,04 | Silniejsza perturbacja |
| 0,08 | Najsilniejsza perturbacja w eksperymencie |

Wartości epsilon określono w skali oryginalnych pikseli [0, 1]. Ponieważ obrazy wejściowe były znormalizowane, implementacja ataku uwzględniała statystyki kanałów RGB podczas generowania perturbacji.

Wagi wytrenowanego modelu nie były modyfikowane. Atak przeprowadzano na kopiach obrazów wejściowych.

### 4.3. Zastosowane metryki

Do oceny skuteczności ataku wykorzystano trzy podstawowe metryki:

**Clean Accuracy**

Dokładność klasyfikacji oryginalnych obrazów, bez zastosowania ataku.

**Robust Accuracy**

Dokładność klasyfikacji obrazów po zastosowaniu perturbacji adversarialnej.

**Attack Success Rate (ASR)**

Procent obrazów, które przed atakiem były klasyfikowane poprawnie, a po zastosowaniu ataku zostały sklasyfikowane błędnie.

ASR obliczano wyłącznie dla obrazów początkowo poprawnie sklasyfikowanych przez model.

### 4.4. Wyniki eksperymentu

W wyniku przeprowadzonych badań uzyskano następujące rezultaty:

| Epsilon | Clean Accuracy | Robust Accuracy | Attack Success Rate |
|---:|---:|---:|---:|
| 0,00 | 78,19% | 78,19% | 0,00% |
| 0,01 | 78,19% | 13,04% | 83,32% |
| 0,02 | 78,19% | 3,30% | 95,78% |
| 0,04 | 78,19% | 1,05% | 98,66% |
| 0,08 | 78,19% | 0,36% | 99,55% |

Wyniki zapisano w pliku:

`results/metrics/fgsm_results.csv`

### 4.5. Analiza wyników

Uzyskane wyniki wskazują na bardzo wysoką podatność badanego modelu CNN na atak FGSM.

Już przy wartości epsilon równej 0,01 dokładność klasyfikacji spadła z 78,19% do 13,04%.

Jednocześnie Attack Success Rate osiągnął wartość 83,32%.

Przy zwiększeniu epsilon do 0,02 dokładność modelu spadła do 3,30%, a skuteczność ataku wzrosła do 95,78%.

Dla wartości epsilon równej 0,04 uzyskano dokładność 1,05% oraz ASR na poziomie 98,66%.

Najsilniejszy badany wariant, epsilon równy 0,08, doprowadził do spadku dokładności klasyfikacji do 0,36%. Attack Success Rate wyniósł wówczas 99,55%.

Wyniki pokazują wyraźną zależność pomiędzy wielkością perturbacji a skutecznością ataku.

### 4.6. Wizualizacja wyników FGSM

W celu przedstawienia wpływu siły ataku na skuteczność klasyfikacji wygenerowano wykres porównujący Robust Accuracy oraz Attack Success Rate dla poszczególnych wartości epsilon.

Wykres zapisano w pliku:

`results/figures/fgsm_analysis.png`

![Wpływ siły ataku FGSM na CNN](../results/figures/fgsm_analysis.png)

### 4.7. Wnioski z eksperymentu FGSM

Eksperyment potwierdził wysoką podatność badanego modelu CNN na nietargetowany atak FGSM.

Wraz ze wzrostem wartości epsilon obserwowano systematyczny spadek dokładności klasyfikacji na zmodyfikowanych obrazach oraz wzrost skuteczności ataku.

Szczególnie istotny jest wynik uzyskany dla epsilon = 0,01, gdzie dokładność modelu spadła z 78,19% do 13,04%.

Oznacza to, że nawet niewielka perturbacja może znacząco wpłynąć na działanie badanego klasyfikatora.

Uzyskane wyniki stanowią punkt odniesienia do dalszych badań nad bardziej zaawansowanymi atakami adversarialnymi oraz metodami zwiększania odporności sieci neuronowych.

---

## 5. Podsumowanie dotychczasowych badań

W dotychczasowej części projektu wykonano:

1. Przygotowanie zbioru CIFAR-10.
2. Analizę danych i rozkładu klas.
3. Normalizację obrazów.
4. Implementację własnej konwolucyjnej sieci neuronowej CNN.
5. Trening modelu bazowego.
6. Podział danych na zbiory treningowy, walidacyjny i testowy.
7. Szczegółową ocenę jakości klasyfikacji.
8. Implementację ataku FGSM.
9. Przeprowadzenie eksperymentów dla pięciu wartości epsilon.
10. Analizę skuteczności ataku na podstawie Robust Accuracy i Attack Success Rate.

Model bazowy osiągnął dokładność testową 78,19%. Po zastosowaniu ataku FGSM dokładność spadła do 13,04% już przy epsilon = 0,01.

Wyniki stanowią podstawę do dalszych eksperymentów, których celem będzie porównanie różnych metod atakowania sieci neuronowych oraz sprawdzenie skuteczności mechanizmów obronnych.

---

## 6. Kolejne etapy badań

Planowane kolejne etapy projektu:

- Implementacja ataku PGD (Projected Gradient Descent).
- Porównanie skuteczności FGSM i PGD.
- Implementacja metod obrony adversarialnej.
- Przeprowadzenie treningu adversarialnego.
- Ocena odporności modeli po zastosowaniu obrony.
- Porównanie wyników wszystkich przeprowadzonych eksperymentów.
- Sformułowanie końcowych wniosków badawczych.

Wyniki kolejnych eksperymentów będą dodawane do niniejszego dokumentu po ich rzeczywistym przeprowadzeniu.


## Eksperyment PGD — wyniki i wnioski

W kolejnym etapie przeprowadzono ocenę podatności bazowej sieci CNN na iteracyjny atak adversarialny PGD (Projected Gradient Descent).

Eksperyment wykonano na zbiorze testowym CIFAR-10 obejmującym 10 000 obrazów. Wykorzystano ten sam model bazowy, którego dokładność klasyfikacji na oryginalnych danych wynosiła 78,19%.

Zastosowano 10 iteracji ataku PGD, random start oraz parametr alpha równy epsilon/4.

### Wyniki eksperymentu

| Epsilon | Robust Accuracy | ASR |
|---:|---:|---:|
| 0,00 | 78,19% | 0,00% |
| 0,01 | 3,84% | 95,09% |
| 0,02 | 0,04% | 99,95% |
| 0,04 | 0,00% | 100,00% |
| 0,08 | 0,00% | 100,00% |

### Wnioski

Eksperyment wykazał bardzo wysoką podatność badanego modelu CNN na atak PGD.

Już przy epsilon = 0,01 dokładność klasyfikacji spadła z 78,19% do 3,84%. Przy epsilon = 0,02 model praktycznie całkowicie utracił zdolność poprawnej klasyfikacji zmodyfikowanych obrazów.

Przy epsilon = 0,04 oraz epsilon = 0,08 skuteczność ataku osiągnęła 100%.

### Porównanie FGSM i PGD

W przeprowadzonych eksperymentach PGD osiągnął niższą dokładność klasyfikacji niż FGSM dla wszystkich niezerowych wartości epsilon.

Wyniki wskazują, że iteracyjny charakter PGD pozwala skuteczniej generować obrazy adversarialne niż jednorazowa perturbacja FGSM.

Uzyskane rezultaty stanowią podstawę do kolejnego etapu projektu, którym będzie implementacja metod zwiększania odporności sieci neuronowej.


## Eksperyment FGSM Adversarial Training — wyniki

W celu zwiększenia odporności bazowej sieci CNN zastosowano metodę FGSM Adversarial Training.

Model trenowano przez 15 epok z wykorzystaniem:
- Optymalizatora Adam.
- Learning rate: 0.001.
- Batch size: 128.
- Epsilon: 0.01.
- Zbioru CIFAR-10.

Najlepsza odporność walidacyjna wyniosła 56.62%.

### Porównanie z modelem bazowym

| Metryka | Baseline | FGSM Defense |
|---|---:|---:|
| Clean Accuracy | 78.19% | 73.20% |
| FGSM (0.01) | 13.04% | 56.17% |
| PGD (0.01) | 3.84% | 54.49% |

### Wnioski

Zastosowanie FGSM Adversarial Training znacząco poprawiło odporność modelu na badane ataki adversarialne.

Odporność na FGSM wzrosła o 43.13 punktu procentowego, natomiast odporność na PGD wzrosła o 50.65 punktu procentowego.

Zaobserwowano jednocześnie niewielki spadek dokładności klasyfikacji na czystych obrazach z 78.19% do 73.20%.

Wyniki wskazują, że trening adversarialny z wykorzystaniem FGSM może poprawiać odporność również na silniejszy, iteracyjny atak PGD.

Model obronny nie zapewnia jednak pełnej odporności. Przy epsilon = 0.08 dokładność klasyfikacji pod atakiem PGD wyniosła zaledwie 0.37%.

Wyniki uzasadniają przeprowadzenie kolejnego eksperymentu z wykorzystaniem PGD Adversarial Training.
