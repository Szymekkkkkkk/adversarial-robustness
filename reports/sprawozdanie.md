---
title: Ataki i metody zabezpieczeń sieci neuronowych
subtitle: Sprawozdanie z projektu, Sztuczna Inteligencja 2026/27
author:
  - Szymon Kaletka
  - Radosław Podgórski
lang: pl
---

# Wstęp

Sieci neuronowe osiągają wysoką skuteczność w klasyfikacji obrazów, ale można je oszukać niewielką, celowo dobraną zmianą obrazu, często niewidoczną dla człowieka. Taki zmieniony obraz nazywa się przykładem adversarialnym.

Celem projektu jest:

1. wytrenowanie własnej sieci splotowej (CNN) klasyfikującej obrazy CIFAR-10,
2. sprawdzenie, jak bardzo obniżają jej skuteczność ataki FGSM i PGD,
3. sprawdzenie, na ile pomaga trening adversarialny w dwóch wariantach (FGSM i PGD),
4. ocena, jak wyniki zależą od metaparametrów modelu i obrony.

Projekt wykonano w bibliotece PyTorch. Metryki i podział do walidacji krzyżowej pochodzą z biblioteki scikit-learn. Do projektu powstała też aplikacja webowa (FastAPI i React), w której można uruchamiać ataki na wytrenowanych modelach.

# Wprowadzenie teoretyczne

## Sieć splotowa

Klasyfikator to funkcja $f_\theta: \mathbb{R}^{3\times 32\times 32} \to \mathbb{R}^{K}$, która obrazowi $x$ przypisuje wektor $K=10$ wartości (logitów) $z = f_\theta(x)$. Parametry $\theta$ to wagi sieci.

**Warstwa splotowa** przesuwa po obrazie filtry o wspólnych wagach. Dla wejścia $x$ o $C$ kanałach i filtra $w^{(m)}$ o rozmiarze $k\times k$ wyjście ma postać

$$y^{(m)}_{i,j} = b^{(m)} + \sum_{c=1}^{C}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} w^{(m)}_{c,u,v}\; x_{c,\,i+u,\,j+v}.$$

Wspólne wagi oznaczają, że ten sam wzorzec jest wykrywany w każdym miejscu obrazu, a liczba parametrów jest dużo mniejsza niż w warstwie w pełni połączonej. Warstwa ma $m_{\text{wy}}(C k^2 + 1)$ parametrów. Przy $k=3$ i dopełnieniu o 1 piksel rozmiar przestrzenny się nie zmienia.

**Batch Normalization** [4] normalizuje każdy kanał statystykami batcha $\mathcal{B}$, a następnie skaluje go uczonymi parametrami $\gamma, \beta$:

$$\hat{x} = \frac{x-\mu_{\mathcal B}}{\sqrt{\sigma^2_{\mathcal B}+\varepsilon_0}}, \qquad y = \gamma\hat{x}+\beta.$$

Podczas ewaluacji używane są średnie kroczące zebrane w treningu. Dlatego przy generowaniu ataków sieć jest przełączana w tryb ewaluacji.

**ReLU**, czyli $\operatorname{ReLU}(x)=\max(0,x)$, wprowadza nieliniowość. **Max pooling** $2\times2$ wybiera maksimum z każdego okna i dwukrotnie zmniejsza wysokość i szerokość mapy cech.

**Dropout** w treningu zeruje każdy neuron z prawdopodobieństwem $p$, a pozostałe mnoży przez $1/(1-p)$. Ogranicza to przeuczenie.

## Funkcja straty i uczenie

Logity są zamieniane na prawdopodobieństwa funkcją softmax, a stratą jest entropia krzyżowa:

$$p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad J(\theta,x,y) = -\log p_y .$$

Wagi minimalizują średnią stratę na zbiorze treningowym:

$$\min_\theta \; \frac{1}{N}\sum_{i=1}^{N} J(\theta,x_i,y_i).$$

Gradient $g_t=\nabla_\theta J$ wyznacza propagacja wsteczna. Używany jest optymalizator **Adam** [5], który śledzi średnie kroczące gradientu i jego kwadratu:

$$m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2,$$
$$\theta_t=\theta_{t-1}-\eta\,\frac{m_t/(1-\beta_1^t)}{\sqrt{v_t/(1-\beta_2^t)}+\varepsilon_0},$$

gdzie $\eta$ to learning rate, $\beta_1=0{,}9$ i $\beta_2=0{,}999$.

## Ataki adversarialne

Atakujący szuka perturbacji $\delta$, która zwiększa stratę, ale zmienia każdy piksel najwyżej o $\epsilon$ (norma $L_\infty$):

$$\max_{\|\delta\|_\infty\le\epsilon} J(\theta,x+\delta,y).$$

Piksele są tu w skali $[0,1]$, więc $\epsilon=0{,}01$ to około 2,6 poziomu jasności z 255. Badane są ataki typu white-box (atakujący zna wagi) i nietargetowane (wystarczy dowolna błędna klasa).

**FGSM** (Fast Gradient Sign Method) [1] przybliża stratę funkcją liniową, $J(x+\delta)\approx J(x)+\delta^{\top}\nabla_x J$. Maksimum tego wyrażenia przy ograniczeniu $L_\infty$ daje jeden krok w kierunku znaku gradientu:

$$x_{adv}=x+\epsilon\cdot\operatorname{sign}\big(\nabla_x J(\theta,x,y)\big).$$

**PGD** (Projected Gradient Descent) [2] powtarza mniejsze kroki o długości $\alpha$, startując z losowego punktu, i po każdym rzutuje wynik na dozwolony obszar:

$$x^{(0)}=x+u,\; u\sim\mathcal{U}(-\epsilon,\epsilon),\qquad x^{(t+1)}=\Pi_{\mathcal{S}}\Big(x^{(t)}+\alpha\operatorname{sign}\nabla_x J(\theta,x^{(t)},y)\Big),$$

gdzie $\mathcal{S}=\{x' : \|x'-x\|_\infty\le\epsilon,\; x'\in[0,1]^{3\times 32\times 32}\}$. Rzut $\Pi_{\mathcal S}$ to przycięcie wartości do przedziału. PGD jest silniejszy od FGSM, bo uwzględnia zmiany gradientu po drodze.

Sieć przyjmuje dane znormalizowane, dlatego w kodzie $\epsilon$ i $\alpha$ są dzielone przez odchylenie standardowe każdego kanału. Ograniczenie w skali pikseli pozostaje takie samo.

## Trening adversarialny

Obrona polega na uczeniu sieci na najtrudniejszych obrazach z dozwolonego otoczenia [2]:

$$\min_\theta\;\mathbb{E}_{(x,y)}\Big[\max_{\|\delta\|_\infty\le\epsilon}J(\theta,x+\delta,y)\Big].$$

Wewnętrzne maksimum przybliża atak. **FGSM Defense** używa jednego kroku FGSM, a **PGD Defense** dziesięciu kroków PGD, co jest kilkukrotnie droższe. Trening jednokrokowy może przy większym $\epsilon$ zawieść: sieć uczy się bronić tylko przed FGSM, a jej odporność na PGD spada niemal do zera. Zjawisko to nosi nazwę *catastrophic overfitting* [3].

## Metryki

Dla $N$ obrazów testowych i predykcji $\hat y$:

- **Clean accuracy**: odsetek poprawnych predykcji na oryginalnych obrazach.
- **Robust accuracy**: odsetek poprawnych predykcji na obrazach po ataku.
- **Attack success rate (ASR)**: odsetek obrazów błędnie sklasyfikowanych po ataku wśród tych, które wcześniej były sklasyfikowane poprawnie.
- **Precision**, **recall** i **F1** dla każdej klasy: $P=\frac{TP}{TP+FP}$, $R=\frac{TP}{TP+FN}$, $F_1=\frac{2PR}{P+R}$.

# Dane wejściowe

## Opis zbioru

CIFAR-10 [6] zawiera 60 000 kolorowych obrazów $32\times32$ piksele w 10 klasach: samolot, samochód, ptak, kot, jeleń, pies, żaba, koń, statek i ciężarówka. Projekt używa trzech rozłącznych części:

| Część | Liczba obrazów | Zastosowanie |
|---|---:|---|
| Treningowa | 45 000 | uczenie wag |
| Walidacyjna | 5 000 | wybór najlepszej epoki i metaparametrów obrony |
| Testowa | 10 000 | wyłącznie ocena końcowa |

Część walidacyjna jest losowo wydzielona z oryginalnego zbioru treningowego (seed 42).

![Przykładowe obrazy ze zbioru CIFAR-10](../results/figures/sample_images.png)

## Analiza statystyczna

Zbiór jest idealnie zbalansowany: w części treningowej każda klasa ma 5000 obrazów, a w testowej 1000. Accuracy jest więc miarodajną metryką, a losowy klasyfikator osiągnąłby 10%.

![Liczba obrazów w klasach oryginalnego zbioru treningowego](../results/figures/class_distribution.png)

Statystyki kanałów obliczono na 50 000 obrazów treningowych, w skali $[0,1]$:

| Kanał | Średnia $\mu$ | Odchylenie $\sigma$ |
|---|---:|---:|
| R | 0,4914 | 0,2470 |
| G | 0,4822 | 0,2435 |
| B | 0,4465 | 0,2616 |

Kanał niebieski ma najniższą średnią i największy rozrzut. Na histogramie widać też wyraźny szczyt przy wartości 255, czyli dużo prześwietlonych pikseli i białych teł.

![Rozkład wartości pikseli w kanałach RGB](../results/figures/pixel_histogram.png)

Klasy różnią się średnim kolorem:

| Klasa | R | G | B | Jasność (średnia) | Odchylenie |
| --- | ---: | ---: | ---: | ---: | ---: |
| airplane | 0,526 | 0,560 | 0,589 | 0,558 | 0,254 |
| automobile | 0,471 | 0,455 | 0,447 | 0,458 | 0,270 |
| bird | 0,489 | 0,491 | 0,424 | 0,468 | 0,233 |
| cat | 0,495 | 0,456 | 0,416 | 0,456 | 0,258 |
| deer | 0,472 | 0,465 | 0,378 | 0,438 | 0,216 |
| dog | 0,500 | 0,465 | 0,417 | 0,460 | 0,250 |
| frog | 0,470 | 0,438 | 0,345 | 0,418 | 0,229 |
| horse | 0,502 | 0,480 | 0,417 | 0,466 | 0,249 |
| ship | 0,490 | 0,525 | 0,555 | 0,523 | 0,249 |
| truck | 0,499 | 0,485 | 0,478 | 0,487 | 0,273 |

Najjaśniejsze są samoloty i statki. Tylko w tych dwóch klasach kanał niebieski ma najwyższą średnią, co wynika z tła: nieba i wody. Najciemniejsza jest klasa żaby. Średnie obrazy klas są rozmyte, więc sam kolor ani położenie nie wystarczą do klasyfikacji i potrzebny jest model wykrywający lokalne wzorce.

![Średni obraz każdej klasy](../results/figures/class_mean_images.png)

## Normalizacja

Piksele są najpierw skalowane z zakresu 0–255 do $[0,1]$, a potem standaryzowane osobno w każdym kanale:

$$z_{c,i,j}=\frac{x_{c,i,j}-\mu_c}{\sigma_c}.$$

Wejścia mają dzięki temu średnią bliską 0 i odchylenie bliskie 1, co ułatwia uczenie. Statystyki pochodzą tylko ze zbioru treningowego. Obejmują one też 5000 obrazów użytych później do walidacji, ale wpływ tego na 6 liczb wyznaczonych z 50 000 obrazów jest pomijalny.

# Model i konfiguracja

| Blok | Warstwy | Rozmiar wyjścia | Parametry |
|---|----------------|-------|-----:|
| 1 | splot 3→32, BatchNorm, ReLU, MaxPool | $32\times16\times16$ | 960 |
| 2 | splot 32→64, BatchNorm, ReLU, MaxPool | $64\times8\times8$ | 18 624 |
| 3 | splot 64→128, BatchNorm, ReLU, MaxPool | $128\times4\times4$ | 74 112 |
| 4 | w pełni połączona 2048→256, ReLU, Dropout | 256 | 524 544 |
| 5 | w pełni połączona 256→10 | 10 | 2 570 |
| | **Razem** | | **620 810** |

Wszystkie trzy modele mają tę samą architekturę i ustawienia: 15 epok, Adam, learning rate 0,001, batch size 128, dropout 0,3, seed 42. Różnią się tylko danymi treningowymi:

| Model | Obrazy w treningu | Wybór najlepszej epoki |
|---|---|---|
| Baseline | czyste | accuracy na walidacji |
| FGSM Defense | FGSM, $\epsilon=0{,}01$ | odporność na FGSM na walidacji |
| PGD Defense | PGD, $\epsilon=0{,}01$, $\alpha=0{,}0025$, 10 kroków, losowy start | odporność na PGD na walidacji |

W ewaluacji użyto $\epsilon\in\{0{,}01;\,0{,}02;\,0{,}04;\,0{,}08\}$. PGD wykonywał 10 kroków o długości $\alpha=\epsilon/4$ z losowym startem. Daje to 24 konfiguracje: 3 modele, 2 ataki i 4 wartości $\epsilon$.

# Badania symulacyjne i ocena jakości

## Model bazowy na czystych danych

Model bazowy osiągnął 79,18% na zbiorze walidacyjnym i **78,19%** na testowym. Wyniki dla poszczególnych klas:

| Klasa | Precision | Recall | F1 |
| --- | ---: | ---: | ---: |
| airplane | 0,76 | 0,85 | 0,81 |
| automobile | 0,88 | 0,89 | 0,89 |
| bird | 0,68 | 0,72 | 0,70 |
| cat | 0,68 | 0,51 | 0,58 |
| deer | 0,77 | 0,74 | 0,75 |
| dog | 0,66 | 0,76 | 0,70 |
| frog | 0,90 | 0,76 | 0,82 |
| horse | 0,77 | 0,86 | 0,81 |
| ship | 0,89 | 0,88 | 0,88 |
| truck | 0,84 | 0,86 | 0,85 |
| **Średnia** | **0,78** | **0,78** | **0,78** |

![Macierz pomyłek modelu bazowego (wiersze: klasa prawdziwa, kolumny: przewidziana)](../results/figures/confusion_matrix_baseline.png)

Najlepiej rozpoznawane są samochody, statki i ciężarówki, czyli obiekty o sztywnym kształcie. Najsłabiej wypada kot: model poprawnie rozpoznał 507 z 1000 kotów, a 196 uznał za psy. Pojazdy też są mylone głównie między sobą: 69 samochodów uznano za ciężarówki, a 64 ciężarówki za samochody.

## Działanie ataku

![Atak PGD z $\epsilon=0{,}02$ na model bazowy. Nad obrazami podano przewidzianą klasę i jej prawdopodobieństwo](../results/figures/attack_examples.png)

Zmiana jest prawie niewidoczna, a mimo to model podaje błędną klasę z prawdopodobieństwem co najmniej 93%. Pewność modelu nie jest więc sygnałem ostrzegawczym.

## Porównanie trzech modeli

Dokładność na oryginalnych i zaatakowanych obrazach testowych (10 000 obrazów), w procentach:

| Atak | $\epsilon$ | Baseline | FGSM Defense | PGD Defense |
| --- | ---: | ---: | ---: | ---: |
| brak ataku | – | 78,19 | 73,20 | 72,28 |
| FGSM | 0,01 | 13,04 | 56,17 | 55,49 |
| FGSM | 0,02 | 3,25 | 41,48 | 40,61 |
| FGSM | 0,04 | 1,00 | 21,42 | 20,72 |
| FGSM | 0,08 | 0,35 | 5,65 | 5,15 |
| PGD | 0,01 | 3,92 | 54,53 | 53,91 |
| PGD | 0,02 | 0,04 | 35,53 | 35,41 |
| PGD | 0,04 | 0,00 | 10,03 | 10,07 |
| PGD | 0,08 | 0,00 | 0,34 | 0,23 |

![Odporność modeli na atak FGSM](../results/figures/final_fgsm_comparison.png)

![Odporność modeli na atak PGD](../results/figures/final_pgd_comparison.png)

Skuteczność ataków (ASR), w procentach:

| Atak | $\epsilon$ | Baseline | FGSM Defense | PGD Defense |
| --- | ---: | ---: | ---: | ---: |
| FGSM | 0,01 | 83,32 | 23,27 | 23,23 |
| FGSM | 0,02 | 95,84 | 43,33 | 43,82 |
| FGSM | 0,04 | 98,72 | 70,74 | 71,33 |
| FGSM | 0,08 | 99,57 | 92,28 | 92,87 |
| PGD | 0,01 | 94,99 | 25,51 | 25,42 |
| PGD | 0,02 | 99,95 | 51,46 | 51,01 |
| PGD | 0,04 | 100,00 | 86,30 | 86,07 |
| PGD | 0,08 | 100,00 | 99,54 | 99,68 |

Wnioski z porównania:

- **Model bazowy nie jest odporny.** Przy $\epsilon=0{,}01$ jego dokładność spada z 78,19% do 13,04% po ataku FGSM i do 3,92% po PGD. Przy $\epsilon=0{,}04$ PGD oszukuje go zawsze.
- **Obie obrony działają.** Przy PGD z $\epsilon=0{,}01$ dokładność rośnie z około 4% do około 54%.
- **Obrona kosztuje.** Dokładność na czystych obrazach spada o 4,99 punktu procentowego (FGSM Defense) i o 5,91 (PGD Defense).
- **Obrona ma granice.** Oba modele uczono na $\epsilon=0{,}01$. Przy ośmiokrotnie silniejszym ataku PGD ich dokładność spada poniżej 1%.

## Czy różnica między obronami jest rzeczywista

W tabeli FGSM Defense wypada nieco lepiej od PGD Defense w większości konfiguracji. Każdy z tych modeli wytrenowano jednak tylko raz. Wszystkie trzy treningi powtórzono więc dla seedów 42, 43 i 44, które sterują wagami początkowymi, kolejnością danych i losowym startem PGD. Podział na część treningową i walidacyjną pozostał ten sam. Tabela podaje średnią i odchylenie standardowe dokładności na zbiorze testowym, w procentach:

| Atak | $\epsilon$ | Baseline | FGSM Defense | PGD Defense |
| --- | ---: | ---: | ---: | ---: |
| brak ataku | – | 78,41 ± 0,51 | 73,58 ± 0,35 | 72,63 ± 0,42 |
| FGSM | 0,01 | 15,48 ± 1,61 | 55,82 ± 0,68 | 56,17 ± 0,46 |
| FGSM | 0,02 | 3,84 ± 0,37 | 40,17 ± 0,55 | 41,11 ± 0,36 |
| FGSM | 0,04 | 1,29 ± 0,27 | 19,78 ± 0,34 | 20,51 ± 0,02 |
| FGSM | 0,08 | 1,08 ± 0,51 | 5,03 ± 0,17 | 4,92 ± 0,17 |
| PGD | 0,01 | 5,06 ± 1,08 | 53,69 ± 0,71 | 54,47 ± 0,45 |
| PGD | 0,02 | 0,07 ± 0,01 | 33,44 ± 0,47 | 35,22 ± 0,55 |
| PGD | 0,04 | 0,00 ± 0,00 | 8,95 ± 0,22 | 9,92 ± 0,34 |
| PGD | 0,08 | 0,00 ± 0,00 | 0,20 ± 0,02 | 0,21 ± 0,05 |

![Średnia i odchylenie standardowe z trzech treningów](../results/figures/multi_seed.png)

Powtórzenia zmieniają wniosek z pojedynczego treningu:

- **PGD Defense jest nieco odporniejszy na PGD.** Dla $\epsilon=0{,}01$; $0{,}02$ i $0{,}04$ wygrywa przy każdym z trzech seedów, średnio o 0,79, 1,78 i 0,97 punktu procentowego.
- **FGSM Defense jest nieco dokładniejszy na czystych obrazach**, średnio o 0,95 punktu procentowego, również przy każdym seedzie.
- Przy $\epsilon=0{,}08$ oba modele zawodzą, a różnica jest pomijalna.

Różnice między obronami są małe w porównaniu z różnicą między modelem z obroną i bez niej. Przewaga FGSM Defense w głównej tabeli to efekt pojedynczego treningu. Wynik jest zgodny z teorią: uczenie na silniejszym ataku daje nieco większą odporność, ale tu, przy małym $\epsilon$, zysk jest niewielki, a trening kilkukrotnie droższy.

Sprawdzono też, czy odporność nie jest pozorna, czyli czy PGD nie był po prostu za słaby. Na losowych 2000 obrazach testowych atak wzmocniono do 50 kroków i 3 losowych startów ($\epsilon=0{,}01$, $\alpha=0{,}001$):

| Model | PGD, 10 kroków | PGD, 50 kroków, 3 starty |
|---|---:|---:|
| FGSM Defense | 53,90% | 53,75% |
| PGD Defense | 55,15% | 54,60% |

Wynik prawie się nie zmienił, więc atak z 10 krokami dobrze mierzy odporność.

# Dobór metaparametrów

## Grid search z walidacją krzyżową

Dla modelu bazowego sprawdzono wszystkie kombinacje trzech metaparametrów:

- learning rate: 0,0003; 0,001; 0,003,
- dropout: 0; 0,3; 0,5,
- batch size: 64; 128.

Każdą z 18 konfiguracji oceniono 3-krotną stratyfikowaną walidacją krzyżową na 50 000 obrazów treningowych, co daje 54 treningi. W każdym model uczył się na 2/3 danych przez 10 epok, a oceniano go na pozostałej 1/3. Porównywana jest dokładność po ostatniej epoce, żeby nie wybierać najlepszej epoki na tych samych danych, które służą do oceny. Zbiór testowy nie brał udziału w doborze.

| Learning rate | Dropout | Batch size | Accuracy, średnia ± odchylenie (%) |
| ---: | ---: | ---: | ---: |
| 0,001 | 0,3 | 64 | 76,87 ± 0,64 |
| 0,001 | 0,5 | 128 | 76,63 ± 0,57 |
| 0,001 | 0,5 | 64 | 76,46 ± 0,33 |
| 0,001 | 0 | 128 | 75,84 ± 0,74 |
| 0,001 | 0,3 | 128 | 75,69 ± 1,17 |
| 0,003 | 0,3 | 64 | 75,57 ± 1,24 |
| 0,0003 | 0,3 | 64 | 75,56 ± 0,34 |
| 0,001 | 0 | 64 | 75,43 ± 1,31 |
| 0,003 | 0 | 64 | 75,29 ± 0,66 |
| 0,003 | 0,3 | 128 | 75,16 ± 1,54 |
| 0,0003 | 0,5 | 64 | 75,01 ± 0,74 |
| 0,003 | 0 | 128 | 74,58 ± 1,35 |
| 0,0003 | 0,5 | 128 | 74,28 ± 0,29 |
| 0,0003 | 0 | 64 | 74,25 ± 1,55 |
| 0,003 | 0,5 | 64 | 74,23 ± 0,77 |
| 0,0003 | 0,3 | 128 | 73,91 ± 0,52 |
| 0,0003 | 0 | 128 | 72,84 ± 1,13 |
| 0,003 | 0,5 | 128 | 72,24 ± 2,94 |

![Średnia dokładność z walidacji krzyżowej](../results/figures/grid_search.png)

Wnioski:

- **Learning rate ma największe znaczenie.** Pięć najlepszych konfiguracji ma wartość 0,001. Przy 0,0003 model uczy się zbyt wolno, by wykorzystać 10 epok, a przy 0,003 wyniki są gorsze i zwykle mniej stabilne.
- **Dropout** pomaga umiarkowanie. Przy learning rate 0,001 najlepsze konfiguracje mają dropout 0,3 lub 0,5. Połączenie dropoutu 0,5 z learning rate 0,003 wyraźnie szkodzi.
- **Batch size** 64 wypada zwykle nieco lepiej niż 128, ale nie przy każdym dropoucie.

Najlepsza okazała się konfiguracja: learning rate 0,001, dropout 0,3, batch size 64 (76,87%). Konfiguracja użyta w projekcie różni się tylko batch size równym 128 i uzyskała 75,69%, czyli o 1,18 punktu procentowego mniej. Rozrzut między foldami sięga podobnych wartości, dlatego obie konfiguracje wytrenowano jeszcze raz w pełnym trybie (15 epok, 45 000 obrazów, 3 seedy) i oceniono na zbiorze testowym:

| Batch size | Clean accuracy (%) | PGD, $\epsilon=0{,}01$ (%) |
|---:|---:|---:|
| 128 (użyty w projekcie) | 78,41 ± 0,51 | 5,06 ± 1,08 |
| 64 (najlepszy w grid search) | 79,11 ± 0,39 | 6,75 ± 0,81 |

**Czy metaparametry wybrano optymalnie?** Learning rate i dropout tak, w granicach sprawdzonej siatki. Batch size 64 byłby lepszy o około 0,7 punktu procentowego. Nie zmienia to głównego wniosku, bo model bez obrony pozostaje podatny na ataki. Dlatego w porównaniu obron zachowano batch size 128, taki sam dla wszystkich trzech modeli.

Strata treningowa po 15 epokach spada poniżej 0,3, a dokładność walidacyjna zatrzymuje się w okolicy 79%, co wskazuje na przeuczenie. Kolejnym krokiem mogłaby być augmentacja danych, na przykład losowe odbicia i przesunięcia obrazów.

## Epsilon w treningu adversarialnym

Najważniejszym parametrem obrony jest $\epsilon$, z którym generowane są obrazy treningowe. Oba warianty wytrenowano dla $\epsilon\in\{0{,}01;\,0{,}02;\,0{,}04\}$ (seed 42). Dokładność na zbiorze walidacyjnym, w procentach:

| Trening | $\epsilon$ w treningu | Czyste | PGD 0,01 | PGD 0,02 | PGD 0,04 | PGD 0,08 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FGSM | 0,01 | 73,46 | 54,98 | 35,62 | 9,68 | 0,22 |
| FGSM | 0,02 | 67,48 | 55,38 | 42,34 | 20,40 | 2,38 |
| FGSM | 0,04 | 54,16 | 47,40 | 41,06 | 28,86 | 10,38 |
| PGD | 0,01 | 73,42 | 55,44 | 36,36 | 10,86 | 0,32 |
| PGD | 0,02 | 64,92 | 54,44 | 42,48 | 21,56 | 2,34 |
| PGD | 0,04 | 50,64 | 44,80 | 40,14 | 30,30 | 12,68 |

![Wpływ epsilon użytego w treningu na dokładność walidacyjną](../results/figures/epsilon_study.png)

Wnioski:

- **Większe $\epsilon$ w treningu chroni przed silniejszymi atakami, ale kosztuje dokładność.** W PGD Defense przejście z 0,01 na 0,04 podnosi odporność na PGD z $\epsilon=0{,}04$ z 10,86% do 30,30%, a dokładność na czystych obrazach spada z 73,42% do 50,64%.
- **Najlepiej trenować z $\epsilon$ zbliżonym do spodziewanego ataku.** Dla ataków 0,02 i 0,04 najlepszy jest trening z tą samą wartością. Dla ataku 0,01 wartości 0,01 i 0,02 dają prawie to samo, ale 0,01 zachowuje wyższą dokładność na czystych obrazach.
- **Wartość 0,02 to rozsądny kompromis**, jeśli liczy się odporność na silniejsze ataki: podwaja odporność na PGD z $\epsilon=0{,}04$ kosztem 6–9 punktów procentowych dokładności na czystych obrazach. Wartość 0,01 użyta w projekcie jest właściwa dla słabych ataków.
- **Nie wystąpił *catastrophic overfitting*.** Nawet przy $\epsilon=0{,}04$ model uczony na FGSM zachowuje 28,86% odporności na PGD.

# Ograniczenia

- Użyto jednego zbioru danych i jednej, niewielkiej architektury.
- Trzy seedy pozwalają oszacować rozrzut, ale to wciąż mała próba. Badanie $\epsilon$ wykonano dla jednego seeda.
- Grid search dotyczył tylko modelu bazowego i 10 epok. Najlepsze ustawienia dla treningu adversarialnego mogą być inne.
- Badano ataki z normą $L_\infty$ i pełnym dostępem do modelu. Odporność na inne ataki może być niższa.
- Główne modele wytrenowano na Apple MPS. Badania metaparametrów i powtórzenia wykonano na CPU, a treningi używały tam precyzji bfloat16. Ewaluacja powtórzeń na zbiorze testowym odbywała się w pełnej precyzji.
- Grid search liczono na dwóch komputerach. Dwa treningi wykonane na obu dały wyniki różne o 0,06 i 0,67 punktu procentowego mimo tego samego seeda. Różnic mniejszych niż około 1 punkt procentowy między konfiguracjami nie należy więc uznawać za rozstrzygające.

# Wnioski

1. Zwykła sieć CNN o dokładności 78,19% jest praktycznie bezbronna. Atak PGD zmieniający piksele o najwyżej 1% zakresu obniża jej dokładność do 3,92%.
2. Trening adversarialny podnosi dokładność pod tym atakiem do około 54%, kosztem 5–6 punktów procentowych na czystych obrazach.
3. Trening PGD daje średnio nieco większą odporność na PGD niż trening FGSM, a trening FGSM nieco wyższą dokładność na czystych obrazach. Różnice nie przekraczają 2 punktów procentowych i było je widać dopiero po powtórzeniu treningów z różnymi seedami.
4. Learning rate 0,001 i dropout 0,3 są dobrze dobrane. Batch size 64 zamiast 128 poprawiłby model bazowy o około 0,7 punktu procentowego.
5. Najważniejszym parametrem obrony jest $\epsilon$ użyty w treningu. Powinien odpowiadać sile ataku, przed którym model ma chronić.
6. Żadna z obron nie działa przy $\epsilon=0{,}08$, jeśli model trenowano z $\epsilon=0{,}01$. Trening adversarialny zmniejsza ryzyko, ale go nie usuwa.

# Wykorzystanie narzędzi AI

W projekcie korzystaliśmy z narzędzi sztucznej inteligencji, w tym z asystenta Claude (Anthropic). AI wspierało naukę, analizę i rozwój implementacji podstawowej wersji projektu. Asystent Claude dodatkowo:

- sprawdził kod i wyniki oraz wskazał błędy, które następnie poprawił,
- przygotował kod i przeprowadził badania z rozdziałów 5.4 i 6 (powtórzenia dla trzech seedów, silniejszy atak PGD, grid search i badanie $\epsilon$) oraz przeliczył wyniki z rozdziału 5.3,
- uzupełnił notatnik z analizą danych i testy,
- przygotował tekst tego sprawozdania na podstawie kodu i wyników projektu.

# Literatura

1. I. Goodfellow, J. Shlens, C. Szegedy, *Explaining and Harnessing Adversarial Examples*, ICLR 2015, [arXiv:1412.6572](https://arxiv.org/abs/1412.6572).
2. A. Madry i in., *Towards Deep Learning Models Resistant to Adversarial Attacks*, ICLR 2018, [arXiv:1706.06083](https://arxiv.org/abs/1706.06083).
3. E. Wong, L. Rice, J. Z. Kolter, *Fast is better than free: Revisiting adversarial training*, ICLR 2020, [arXiv:2001.03994](https://arxiv.org/abs/2001.03994).
4. S. Ioffe, C. Szegedy, *Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*, ICML 2015, [arXiv:1502.03167](https://arxiv.org/abs/1502.03167).
5. D. P. Kingma, J. Ba, *Adam: A Method for Stochastic Optimization*, ICLR 2015, [arXiv:1412.6980](https://arxiv.org/abs/1412.6980).
6. A. Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, raport techniczny, University of Toronto, 2009.

# Dodatek A: repozytorium i uruchomienie {-}

Pełny kod projektu: <https://github.com/Szymekkkkkkk/adversarial-robustness>

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.evaluation.evaluate_defense     # 24 konfiguracje z rozdziału 5
python -m src.evaluation.final_comparison     # wykresy
python -m src.experiments.grid_search         # rozdział 6.1
python -m src.experiments.summarize           # tabele i wykresy badań
uvicorn backend.app.main:app                  # API aplikacji
cd frontend && npm install && npm run dev     # interfejs
```

![Aplikacja: atak PGD z $\epsilon=0{,}08$ na model PGD Defense](../results/figures/app_attacks_lab.png)

# Dodatek B: kod źródłowy {-}

Dodatek zawiera kod modelu, ataków, treningów, ewaluacji, badań metaparametrów i backendu. Kod interfejsu (React) oraz notatnik są w repozytorium i w załączonym archiwum.

