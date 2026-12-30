# Wyniki eksperymentów

## 1. Cel badań

Celem przeprowadzonych eksperymentów jest zbadanie odporności konwolucyjnej sieci neuronowej (CNN) na ataki adversarialne. Badania realizowane są z wykorzystaniem zbioru CIFAR-10.

Projekt obejmuje następujące etapy:

1. Przygotowanie i analizę zbioru danych CIFAR-10.
2. Implementację i trening własnej sieci CNN.
3. Ocenę jakości klasyfikacji modelu bazowego.
4. Implementację i testowanie ataków FGSM oraz PGD.
5. Zastosowanie metod Adversarial Training.
6. Porównanie odporności modelu bazowego i modeli obronnych.
7. Analizę wyników oraz sformułowanie wniosków.

Wyniki ataków w tym raporcie przeliczono 30.12.2026 z zapisanych wag modeli (CPU, PyTorch 2.16). Od pierwszych obliczeń na Apple MPS różnią się o najwyżej kilka setnych punktu procentowego.

Wszystkie wyniki eksperymentów zapisywane są w katalogu `results/metrics/`, natomiast wykresy i wizualizacje w katalogu `results/figures/`.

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
| Ziarno losowości (seed) | 42 |

Podział danych na zbiory treningowy, walidacyjny i testowy wykonywany jest z ustalonym ziarnem losowości 42. Ziarno ustawiane jest również przed inicjalizacją modelu i rozpoczęciem treningu, aby ograniczyć wpływ losowości na przebieg eksperymentu.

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

\[
x_{adv} = x + \epsilon \cdot sign(\nabla_x J(\theta,x,y))
\]

Gdzie:

- \(x\) – oryginalny obraz.
- \(x_{adv}\) – obraz po modyfikacji adversarialnej.
- \(\epsilon\) – parametr określający siłę perturbacji.
- \(J\) – funkcja straty.
- \(\nabla_x J\) – gradient funkcji straty względem obrazu wejściowego.
- \(sign\) – funkcja zwracająca znak poszczególnych wartości gradientu.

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
| 0,02 | 78,19% | 3,25% | 95,84% |
| 0,04 | 78,19% | 1,00% | 98,72% |
| 0,08 | 78,19% | 0,35% | 99,57% |

Wyniki zapisano w pliku:

`results/metrics/fgsm_results.csv`

### 4.5. Analiza wyników

Uzyskane wyniki wskazują na bardzo wysoką podatność badanego modelu CNN na atak FGSM.

Już przy wartości epsilon równej 0,01 dokładność klasyfikacji spadła z 78,19% do 13,04%.

Jednocześnie Attack Success Rate osiągnął wartość 83,32%.

Przy zwiększeniu epsilon do 0,02 dokładność modelu spadła do 3,25%, a skuteczność ataku wzrosła do 95,84%.

Dla wartości epsilon równej 0,04 uzyskano dokładność 1,00% oraz ASR na poziomie 98,72%.

Najsilniejszy badany wariant, epsilon równy 0,08, doprowadził do spadku dokładności klasyfikacji do 0,35%. Attack Success Rate wyniósł wówczas 99,57%.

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

---

## 5. Eksperyment PGD – Projected Gradient Descent

### 5.1. Cel eksperymentu

Kolejnym etapem badań było sprawdzenie podatności bazowej sieci CNN na iteracyjny atak adversarialny PGD (Projected Gradient Descent).

W przeciwieństwie do FGSM, który wykorzystuje pojedynczy krok aktualizacji, PGD wykonuje wiele iteracji, stopniowo modyfikując obraz wejściowy.

Po każdym kroku perturbacja jest rzutowana na dozwolony obszar, dzięki czemu jej wielkość nie przekracza ustalonego ograniczenia epsilon.

### 5.2. Konfiguracja eksperymentu

Eksperyment wykonano na zbiorze testowym CIFAR-10 obejmującym 10 000 obrazów.

Wykorzystano ten sam model bazowy, którego dokładność klasyfikacji na oryginalnych danych wynosiła 78,19%.

Zastosowano następujące parametry:

| Parametr | Wartość |
|---|---:|
| Liczba kroków PGD | 10 |
| Random start | True |
| Alpha | Epsilon / 4 |
| Epsilon | 0,01; 0,02; 0,04; 0,08 |

### 5.3. Wyniki eksperymentu

| Epsilon | Robust Accuracy | ASR |
|---:|---:|---:|
| 0,00 | 78,19% | 0,00% |
| 0,01 | 3,92% | 94,99% |
| 0,02 | 0,04% | 99,95% |
| 0,04 | 0,00% | 100,00% |
| 0,08 | 0,00% | 100,00% |

Wyniki zapisano w pliku:

`results/metrics/pgd_results.csv`

### 5.4. Analiza wyników

Eksperyment wykazał bardzo wysoką podatność badanego modelu CNN na atak PGD.

Już przy epsilon = 0,01 dokładność klasyfikacji spadła z 78,19% do 3,92%.

Przy epsilon = 0,02 model praktycznie całkowicie utracił zdolność poprawnej klasyfikacji zmodyfikowanych obrazów.

Przy epsilon = 0,04 oraz epsilon = 0,08 skuteczność ataku osiągnęła 100%.

Obie ewaluacje (ta i końcowe porównanie w rozdziale 8) używają tego samego seeda losowego startu, dlatego podają ten sam wynik: 3,92%.

W przeprowadzonych eksperymentach PGD osiągnął niższą dokładność klasyfikacji niż FGSM dla wszystkich niezerowych wartości epsilon.

Wyniki wskazują, że iteracyjny charakter PGD pozwala skuteczniej generować obrazy adversarialne niż jednorazowa perturbacja FGSM.

### 5.5. Wizualizacja wyników

Wykres wyników eksperymentu PGD zapisano w:

`results/figures/pgd_analysis.png`

### 5.6. Wnioski z eksperymentu PGD

Atak PGD okazał się szczególnie skuteczny przeciwko modelowi bazowemu.

Wyniki potwierdzają, że sama wysoka dokładność klasyfikacji na czystych danych nie oznacza odporności sieci neuronowej na celowo przygotowane perturbacje.

Uzyskane rezultaty uzasadniają zastosowanie metod obronnych, których skuteczność zostanie oceniona w kolejnych eksperymentach.

---

## 6. FGSM Adversarial Training

### 6.1. Cel eksperymentu

W celu zwiększenia odporności bazowej sieci CNN zastosowano metodę FGSM Adversarial Training.

Metoda polega na generowaniu przykładów adversarialnych podczas treningu i wykorzystywaniu ich jako danych wejściowych w procesie aktualizacji wag modelu.

Celem jest nauczenie sieci poprawnej klasyfikacji nie tylko oryginalnych obrazów, ale również obrazów zawierających perturbacje adversarialne.

### 6.2. Konfiguracja treningu

Model trenowano przez 15 epok z wykorzystaniem następujących parametrów:

| Parametr | Wartość |
|---|---:|
| Liczba epok | 15 |
| Batch size | 128 |
| Optymalizator | Adam |
| Learning rate | 0.001 |
| Epsilon | 0.01 |
| Zbiór danych | CIFAR-10 |
| Ziarno losowości (seed) | 42 |

Podczas generowania przykładów adversarialnych model przełączano w tryb ewaluacyjny, aby zapobiec aktualizacji statystyk Batch Normalization. Następnie model wracał do trybu treningowego w celu aktualizacji wag.

Wartość `Val Loss` w tym treningu jest obliczana dla przykładów walidacyjnych po zastosowaniu ataku FGSM. Nie jest to strata obliczona na czystych obrazach. Dokładność na czystych obrazach i odporność na FGSM są raportowane osobno.

### 6.3. Wyniki treningu

Najlepsza odporność walidacyjna wyniosła 56,62%. W trakcie treningu model był oceniany na zbiorze walidacyjnym, a checkpoint z najlepszą uzyskaną odpornością walidacyjną był zapisywany jako model końcowy. Zbiór testowy nie służył do wyboru checkpointu.

Model zapisano w:

`results/models/cnn_fgsm_adversarial.pth`

Historia treningu:

`results/metrics/fgsm_adversarial_training_history.json`

### 6.4. Wstępne porównanie z modelem bazowym

Na zbiorze testowym uzyskano następujące wyniki:

| Metryka | Baseline | FGSM Defense |
|---|---:|---:|
| Clean Accuracy | 78,19% | 73,20% |
| FGSM (0,01) | 13,04% | 56,17% |
| PGD (0,01) | 3,92% | 54,53% |

Pełne porównanie wszystkich trzech modeli przedstawiono w rozdziale 8.

### 6.5. Wnioski

Zastosowanie FGSM Adversarial Training znacząco poprawiło odporność modelu na badane ataki adversarialne.

Odporność na FGSM przy epsilon = 0,01 wzrosła z 13,04% do 56,17%.

Zaobserwowano jednocześnie spadek dokładności klasyfikacji na czystych obrazach z 78,19% do 73,20%.

Wyniki wskazują, że trening adversarialny z wykorzystaniem FGSM może poprawiać odporność również na iteracyjny atak PGD.

Model obronny nie zapewnia jednak pełnej odporności. Przy większych wartościach epsilon jego skuteczność nadal wyraźnie spada.

---

## 7. PGD Adversarial Training

### 7.1. Cel eksperymentu

W kolejnym etapie projektu zastosowano metodę PGD Adversarial Training.

Celem było sprawdzenie, czy trenowanie modelu na przykładach generowanych przez iteracyjny atak PGD pozwoli uzyskać większą odporność niż w przypadku treningu wykorzystującego FGSM.

Podczas treningu przykłady adversarialne są generowane za pomocą wielokrotnego wykorzystania gradientu funkcji straty. Następnie model jest aktualizowany na podstawie wygenerowanych obrazów.

### 7.2. Konfiguracja treningu

Trening przeprowadzono z wykorzystaniem następujących parametrów:

| Parametr | Wartość |
|---|---:|
| Liczba epok | 15 |
| Batch size | 128 |
| Optymalizator | Adam |
| Learning rate | 0.001 |
| Epsilon | 0.01 |
| Alpha | 0.0025 |
| Liczba kroków PGD | 10 |
| Random start | True |
| Zbiór danych | CIFAR-10 |
| Ziarno losowości (seed) | 42 |

Do generowania przykładów adversarialnych wykorzystano własną implementację ataku PGD.

Podczas generowania perturbacji model znajdował się w trybie ewaluacyjnym. Po wygenerowaniu przykładów przełączano go z powrotem w tryb treningowy.

Wartość `Val Loss` jest obliczana na przykładach walidacyjnych zmodyfikowanych atakiem PGD. Nie należy utożsamiać jej ze stratą na czystych obrazach. Czysta dokładność walidacyjna (`Val Clean Accuracy`) oraz odporność walidacyjna (`Val Robust Accuracy`) są raportowane jako osobne metryki.

### 7.3. Wyniki treningu

Trening zakończono po 15 epokach. Po każdej epoce oceniano model na zbiorze walidacyjnym. Do pliku modelu zapisywano checkpoint osiągający najlepszą odporność walidacyjną, a nie automatycznie wagi z ostatniej epoki. Zbiór testowy pozostawał oddzielony od procesu wyboru checkpointu.

Uzyskano następujące wyniki:

| Metryka | Wynik |
|---|---:|
| Najlepsza odporność walidacyjna | 54,48% |
| Val Clean Accuracy w ostatniej epoce | 73,20% |
| Val Robust Accuracy w ostatniej epoce | 54,38% |
| Train Loss w ostatniej epoce | 1,0685 |
| Train Adversarial Accuracy w ostatniej epoce | 59,97% |
| Val Loss w ostatniej epoce | 1,2087 |

Najlepszy model zapisano w:

`results/models/cnn_pgd_adversarial.pth`

Historia treningu została zapisana w:

`results/metrics/pgd_adversarial_training_history.json`

### 7.4. Analiza wyników treningu

Najlepsza odporność walidacyjna wyniosła 54,48%.

W ostatniej epoce uzyskano odporność walidacyjną 54,38%, a dokładność na czystych danych walidacyjnych wyniosła 73,20%.

Różnica pomiędzy najlepszym wynikiem walidacyjnym a wynikiem ostatniej epoki wyniosła 0,10 punktu procentowego.

Wyniki pokazują, że model nauczył się klasyfikować przykłady adversarialne, jednak sama metoda PGD Adversarial Training nie gwarantuje automatycznie uzyskania lepszej odporności niż trening wykorzystujący FGSM.

### 7.5. Wnioski

PGD Adversarial Training pozwolił uzyskać model o wyraźnie większej odporności niż model bazowy.

Jednocześnie jego skuteczność wymaga bezpośredniego porównania z modelem FGSM Defense na tych samych danych testowych i przy identycznych parametrach ataków.

Takie porównanie przeprowadzono w kolejnym etapie.

---

## 8. Końcowe porównanie trzech modeli

### 8.1. Cel eksperymentu

Ostatni etap badań eksperymentalnych polegał na bezpośrednim porównaniu trzech modeli:

1. CNN Baseline – model bazowy bez treningu adversarialnego.
2. FGSM Defense – model wytrenowany z wykorzystaniem przykładów FGSM.
3. PGD Defense – model wytrenowany z wykorzystaniem przykładów PGD.

Wszystkie modele oceniono na tym samym zbiorze testowym CIFAR-10.

Wykorzystano identyczne konfiguracje ataków FGSM i PGD, aby zapewnić porównywalność wyników.

### 8.2. Konfiguracja końcowej ewaluacji

Zastosowano następujące parametry:

| Parametr | Wartość |
|---|---|
| Zbiór testowy | CIFAR-10 |
| Liczba obrazów testowych | 10 000 |
| Modele | Baseline, FGSM Defense, PGD Defense |
| Ataki | FGSM, PGD |
| Epsilon | 0.01, 0.02, 0.04, 0.08 |
| Liczba kroków PGD | 10 |
| Alpha dla PGD | Epsilon / 4 |
| Random start dla PGD | True |

Łącznie przeprowadzono 24 konfiguracje eksperymentalne: trzy modele, dwa rodzaje ataków oraz cztery wartości epsilon.

Wyniki zapisano w:

`results/metrics/defense_comparison.csv`

### 8.3. Dokładność na czystych danych

W końcowej ewaluacji uzyskano następujące wartości dokładności na oryginalnych obrazach testowych:

| Model | Clean Accuracy |
|---|---:|
| CNN Baseline | 78,19% |
| FGSM Defense | 73,20% |
| PGD Defense | 72,28% |

W porównaniu z modelem bazowym:

- FGSM Defense osiągnął spadek dokładności o 4,99 punktu procentowego.
- PGD Defense osiągnął spadek dokładności o 5,91 punktu procentowego.

Wyniki wskazują na kompromis pomiędzy dokładnością klasyfikacji na czystych danych a odpornością na przykłady adversarialne.

### 8.4. Porównanie odporności na FGSM

| Epsilon | Baseline | FGSM Defense | PGD Defense |
|---:|---:|---:|---:|
| 0,01 | 13,04% | 56,17% | 55,49% |
| 0,02 | 3,25% | 41,48% | 40,61% |
| 0,04 | 1,00% | 21,42% | 20,72% |
| 0,08 | 0,35% | 5,65% | 5,15% |

Wyniki przedstawiają Robust Accuracy na zbiorze testowym.

### 8.5. Porównanie odporności na PGD

| Epsilon | Baseline | FGSM Defense | PGD Defense |
|---:|---:|---:|---:|
| 0,01 | 3,92% | 54,53% | 53,91% |
| 0,02 | 0,04% | 35,53% | 35,41% |
| 0,04 | 0,00% | 10,03% | 10,07% |
| 0,08 | 0,00% | 0,34% | 0,23% |

Wyniki przedstawiają Robust Accuracy na zbiorze testowym.

### 8.6. Analiza porównawcza

Wyniki końcowej ewaluacji wskazują, że obie zastosowane metody treningu adversarialnego znacząco zwiększyły odporność modelu w porównaniu z modelem bazowym.

Dla epsilon = 0,01:

- Baseline uzyskał 13,04% odporności na FGSM oraz 3,92% na PGD.
- FGSM Defense uzyskał 56,17% odporności na FGSM oraz 54,53% na PGD.
- PGD Defense uzyskał 55,49% odporności na FGSM oraz 53,91% na PGD.

Przy silniejszych perturbacjach odporność wszystkich modeli spadała.

W przypadku epsilon = 0,08 odporność na PGD wyniosła:

- Baseline – 0,00%.
- FGSM Defense – 0,34%.
- PGD Defense – 0,23%.

W przeprowadzonym eksperymencie FGSM Defense uzyskał nieznacznie lepsze wyniki niż PGD Defense dla większości badanych konfiguracji.

Nie zaobserwowano zatem przewagi PGD Adversarial Training nad FGSM Adversarial Training w zastosowanej konfiguracji treningowej.

Wynik ten pokazuje, że zastosowanie bardziej złożonego ataku podczas treningu nie musi automatycznie prowadzić do uzyskania lepszego modelu obronnego.

### 8.7. Wizualizacja końcowych wyników

Do przedstawienia rezultatów wykorzystano pięć wykresów.

**Odporność na atak FGSM**

`results/figures/final_fgsm_comparison.png`

![Porównanie odporności modeli na FGSM](../results/figures/final_fgsm_comparison.png)

**Odporność na atak PGD**

`results/figures/final_pgd_comparison.png`

![Porównanie odporności modeli na PGD](../results/figures/final_pgd_comparison.png)

**Dokładność na czystych danych**

`results/figures/final_clean_accuracy.png`

**Attack Success Rate dla FGSM**

`results/figures/final_fgsm_asr.png`

**Attack Success Rate dla PGD**

`results/figures/final_pgd_asr.png`

Podsumowanie wyników modeli zapisano również w:

`results/metrics/final_model_summary.csv`

### 8.8. Wnioski z końcowego porównania

Przeprowadzone porównanie wykazało, że trening adversarialny znacząco poprawił odporność sieci CNN na badane ataki.

Największą poprawę zaobserwowano w porównaniu z modelem bazowym przy epsilon = 0,01.

Jednocześnie obie metody obrony wiązały się ze spadkiem dokładności na czystych obrazach.

W tym pojedynczym treningu FGSM Defense osiągnął nieznacznie lepsze wyniki niż PGD Defense. Powtórzenia z rozdziału 13 pokazują, że średnio nieco odporniejszy na PGD jest PGD Defense.

Przy największej badanej perturbacji, epsilon = 0,08, wszystkie modele obronne również wykazywały znaczną podatność na atak.

Oznacza to, że zastosowane metody zwiększają odporność, ale nie eliminują całkowicie zagrożenia ze strony przykładów adversarialnych.

---

## 9. Ograniczenia przeprowadzonych eksperymentów

Uzyskane wyniki należy interpretować z uwzględnieniem następujących ograniczeń:

1. Badania przeprowadzono z wykorzystaniem jednego zbioru danych – CIFAR-10.
2. Wykorzystano jedną architekturę sieci CNN.
3. Trening modeli obronnych przeprowadzono przez 15 epok.
4. W treningu adversarialnym zastosowano stałą wartość epsilon równą 0,01.
5. W końcowej ewaluacji PGD wykorzystano 10 kroków ataku oraz alpha = epsilon / 4.
6. Główne porównanie opiera się na jednym treningu każdego modelu. Powtórzenia dla trzech ziaren losowości opisano w rozdziale 13.
7. Nie badano wszystkich możliwych konfiguracji parametrów ataków i metod obrony.

Z tego względu uzyskane wyniki opisują skuteczność zastosowanych implementacji i konfiguracji eksperymentalnych. Nie stanowią dowodu, że jedna metoda obrony jest ogólnie lepsza od drugiej we wszystkich możliwych warunkach.

---

## 10. Końcowe podsumowanie badań

W ramach projektu przygotowano i wytrenowano własną konwolucyjną sieć neuronową CNN, a następnie zbadano jej odporność na dwa rodzaje ataków adversarialnych: FGSM i PGD.

Model bazowy osiągnął dokładność testową 78,19%.

Przeprowadzone ataki wykazały wysoką podatność modelu na niewielkie perturbacje. Przy epsilon = 0,01 odporność modelu bazowego wyniosła 13,04% dla FGSM oraz 3,92% dla PGD w końcowej ewaluacji porównawczej.

Następnie zastosowano dwie metody obrony:

- FGSM Adversarial Training.
- PGD Adversarial Training.

Obie metody znacząco poprawiły odporność modelu na badane ataki.

W końcowym porównaniu FGSM Defense osiągnął 56,17% odporności na FGSM i 54,53% na PGD przy epsilon = 0,01. PGD Defense osiągnął odpowiednio 55,49% i 53,91%.

W pojedynczym treningu FGSM Adversarial Training wypadł nieznacznie lepiej, ale średnio z trzech ziaren losowości nieco odporniejszy na PGD jest PGD Adversarial Training (rozdział 13).

Badania wykazały również, że zwiększanie siły perturbacji powoduje spadek skuteczności wszystkich modeli, w tym modeli poddanych treningowi adversarialnemu.

Ostatecznie eksperymenty potwierdziły, że trening adversarialny może znacząco zwiększyć odporność sieci neuronowej na przykłady adversarialne, jednak skuteczność obrony zależy od parametrów treningu, zastosowanego ataku oraz siły perturbacji.

---

## 11. Wykaz najważniejszych plików wynikowych

### Modele

| Plik | Opis |
|---|---|
| `cnn_baseline_validated.pth` | Model bazowy |
| `cnn_fgsm_adversarial.pth` | Model po FGSM Adversarial Training |
| `cnn_pgd_adversarial.pth` | Model po PGD Adversarial Training |

Lokalizacja: `results/models/`

### Wyniki eksperymentów

| Plik | Zawartość |
|---|---|
| `classification_report.csv` | Metryki klasyfikacji modelu bazowego |
| `fgsm_results.csv` | Wyniki ataku FGSM |
| `pgd_results.csv` | Wyniki ataku PGD |
| `defense_comparison.csv` | Końcowe porównanie trzech modeli |
| `final_model_summary.csv` | Podsumowanie metryk modeli |
| `fgsm_adversarial_training_history.json` | Historia treningu FGSM |
| `pgd_adversarial_training_history.json` | Historia treningu PGD |

Lokalizacja: `results/metrics/`

### Wykresy

| Plik | Zawartość |
|---|---|
| `confusion_matrix_baseline.png` | Macierz pomyłek modelu bazowego |
| `fgsm_analysis.png` | Analiza ataku FGSM |
| `pgd_analysis.png` | Analiza ataku PGD |
| `final_fgsm_comparison.png` | Porównanie odporności na FGSM |
| `final_pgd_comparison.png` | Porównanie odporności na PGD |
| `final_clean_accuracy.png` | Porównanie dokładności na czystych danych |
| `final_fgsm_asr.png` | Attack Success Rate dla FGSM |
| `final_pgd_asr.png` | Attack Success Rate dla PGD |

Lokalizacja: `results/figures/`

---

## 12. Reprodukowalność i sposób walidacji treningu

### 12.1. Ustalanie ziarna losowości

W projekcie wprowadzono wspólną konfigurację ziarna losowości. W aktualnej konfiguracji eksperymentów wykorzystywana jest wartość `SEED = 42`, pobierana z modułu `src/utils/reproducibility.py`.

Funkcja `set_seed(SEED)` jest wywoływana przed przygotowaniem danych i inicjalizacją modelu. Dzięki temu ograniczany jest wpływ losowości związanej między innymi z inicjalizacją wag oraz losowym przebiegiem treningu. Wartość ziarna jest również uwzględniana w wynikach eksperymentów, aby można było odtworzyć zastosowaną konfigurację.

W przypadku podziału CIFAR-10 na zbiory treningowy i walidacyjny przekazanie ziarna do funkcji `get_data_loaders` pozwala zachować ten sam podział danych przy kolejnych uruchomieniach z tą samą konfiguracją.

W treningu PGD zastosowano dodatkowo osobne generatory losowe dla losowego startu ataku: generator treningowy korzysta z ziarna `SEED + 2`, a generator walidacyjny z ziarna `SEED + 3`. Rozdzielenie generatorów pozwala niezależnie kontrolować losowość wykorzystywaną podczas generowania przykładów treningowych i walidacyjnych.

Ustalenie ziarna nie oznacza gwarancji identycznych wyników bit po bicie na każdym urządzeniu i w każdym środowisku obliczeniowym. Operacje wykonywane na akceleratorze Apple MPS mogą podlegać ograniczeniom deterministyczności.

### 12.2. Rozdzielenie zbiorów treningowego, walidacyjnego i testowego

W eksperymentach zachowano rozdzielenie trzech części zbioru CIFAR-10:

- **Train (45 000 obrazów)** – wykorzystywany do aktualizacji wag sieci.
- **Validation (5 000 obrazów)** – wykorzystywany do monitorowania jakości modelu i wyboru najlepszego checkpointu.
- **Test (10 000 obrazów)** – wykorzystywany do końcowej oceny wybranego modelu.

Wyniki walidacyjne służą do podejmowania decyzji w trakcie treningu, natomiast wyniki testowe są raportowane po zakończeniu procesu uczenia. Takie rozdzielenie ogranicza ryzyko dopasowania modelu do zbioru testowego.

### 12.3. Sposób obliczania średniej straty

Średnia strata dla treningu, walidacji i testowania jest obliczana z uwzględnieniem liczby próbek w każdym batchu. Ponieważ funkcja `CrossEntropyLoss` zwraca domyślnie średnią stratę dla bieżącego batcha, wartość ta jest mnożona przez liczbę obrazów w batchu. Następnie suma ważonych strat jest dzielona przez łączną liczbę przetworzonych próbek:

\[
L_{avg} = \frac{\sum_{i=1}^{B} L_i \cdot n_i}{\sum_{i=1}^{B} n_i}
\]

gdzie `L_i` oznacza średnią stratę batcha, a `n_i` liczbę próbek w tym batchu. Takie obliczenie prawidłowo uwzględnia również ostatni batch, który może być mniejszy od pozostałych.

### 12.4. Kryterium wyboru checkpointów

W treningu modelu bazowego checkpoint wybierany jest na podstawie najlepszej dokładności klasyfikacji na zbiorze walidacyjnym (`Validation Accuracy`).

W przypadku modeli adversarialnych kryterium wyboru stanowi najlepsza odporność walidacyjna (`Validation Robust Accuracy`) uzyskana podczas treningu z zastosowaniem odpowiedniej metody obrony.

Oznacza to, że wynik zapisany jako najlepszy wynik walidacyjny może pochodzić z wcześniejszej epoki, a nie z ostatniej epoki treningu. Przykładowo dla PGD Adversarial Training najlepsza odporność walidacyjna wyniosła 54,48%, natomiast odporność w ostatniej epoce wyniosła 54,38%.

### 12.5. Interpretacja wyników i ograniczenia reprodukowalności

Zastosowanie ustalonego ziarna poprawia możliwość odtworzenia konfiguracji eksperymentu, ale wyniki w rozdziałach 2–8 pochodzą z jednego treningu każdego modelu. Należy je traktować jako rezultaty konkretnych uruchomień i konfiguracji, a nie jako średnie statystyczne z wielu powtórzeń.

Wyniki uzyskane podczas testów API z ograniczoną liczbą próbek, na przykład 128 lub 1000 obrazów, są eksperymentami wykonywanymi na podzbiorze danych testowych. Nie należy utożsamiać ich bezpośrednio z wynikami końcowej ewaluacji przeprowadzonej na pełnym zbiorze testowym obejmującym 10 000 obrazów.

---

## 13. Powtórzenia i dobór metaparametrów

Badania uzupełniające opisano w całości w `reports/sprawozdanie.md` (rozdziały 5.4 i 6). Wyniki zapisano w:

| Plik w `results/metrics/` | Zawartość |
|---|---|
| `multi_seed_runs.csv`, `multi_seed_summary.csv` | Trzy modele wytrenowane dla ziaren 42, 43 i 44 |
| `grid_search_summary.csv`, `grid_search/` | 18 konfiguracji, 3-krotna walidacja krzyżowa |
| `epsilon_study_validation.csv` | Trening obronny z epsilon 0,01; 0,02; 0,04 |
| `studies/` | Pełne wyniki i historie pojedynczych treningów |
