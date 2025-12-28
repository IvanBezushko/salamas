# MASTERCLASS: REKURENCYJNE SIECI NEURONOWE (RNN)
**Od Teorii do Praktyki – Kompletny Skrypt Szkoleniowy**

---

## WSTĘP: Dlaczego RNN?

Tradycyjne sieci neuronowe mają jedno kluczowe ograniczenie: wymagają ustalonych rozmiarów wejścia i wyjścia. Świat rzeczywisty rzadko jest tak uporządkowany.

* [cite_start]**Dane o zmiennej długości:** RNN potrafią obsługiwać sekwencje o dowolnej długości, w przeciwieństwie do sztywnych ram sieci feedforward[cite: 11].
* [cite_start]**Zależności sekwencyjne:** W zadaniach takich jak generowanie tekstu, tłumaczenie czy rozpoznawanie mowy, kolejność i kontekst mają kluczowe znaczenie[cite: 12].
* [cite_start]**Pamięć stanu ukrytego:** RNN utrzymują wewnętrzny stan $h_t$, który podsumowuje informacje z przeszłości, aby wykorzystać je do przyszłych predykcji [cite: 13-14].

---

## MODUŁ 1: Zmiana Paradygmatu (The RNN Paradigm Shift)

### Ograniczenia sieci klasycznych
[cite_start]Tradycyjne sieci neuronowe (Feedforward NN) działają w trybie pojedynczego przepływu (single pass flow) – od ustalonego wejścia do ustalonego wyjścia [cite: 163-165]. Nie posiadają mechanizmu pamięci, który łączyłby obecne przetwarzanie z poprzednim krokiem.

### Przewaga Podejścia Rekurencyjnego
RNN wprowadzają fundamentalną zmianę:
1.  [cite_start]**Zmienne sekwencje:** Przetwarzają wejście sekwencyjnie, adaptując wyjście w każdym kroku[cite: 169].
2.  [cite_start]**Połączenia rekurencyjne:** Posiadają pętle zwrotne, które pozwalają na ewolucję stanu ukrytego w czasie [cite: 167-168].
3.  **Kontekst:** Utrzymują kontekst całej sekwencji, co jest kluczowe w modelowaniu języka czy szeregów czasowych.

**Zastosowania w świecie rzeczywistym:**
[cite_start]Modelowanie sekwencyjne jest niezbędne w rozpoznawaniu mowy (Audio $\rightarrow$ Tekst), tłumaczeniu maszynowym (Seq2Seq), prognozowaniu popytu oraz analizie szeregów czasowych [cite: 154-160].

---

## MODUŁ 2: Dyskretne Systemy Dynamiczne

### RNN jako System Dynamiczny
Matematycznie, RNN to układy dynamiczne rozwinięte w bardzo głębokie sieci neuronowe. [cite_start]Kluczową cechą jest to, że **wagi są współdzielone (shared weights)** w każdym kroku czasowym[cite: 22]. [cite_start]Pozwala to na przetwarzanie sekwencji o dowolnej długości przy zachowaniu efektywności parametrów[cite: 24].

### Równania Rdzenne (Core Equations)
[cite_start]W każdym kroku czasowym $t$, sieć wykonuje następujące operacje[cite: 19, 21]:

1.  **Aktualizacja Stanu:** $h_{t}=f(h_{t-1},x_{t})$
    [cite_start]Stan ukryty $h_t$ podsumowuje całą historię sekwencji[cite: 23]. Funkcja $f$ (zazwyczaj nieliniowa, np. tanh) łączy poprzedni stan z nowym wejściem.

2.  **Predykcja:** $p(x_{t+1}|x_{1},...,x_{t}) = g(h_{t})$
    Wyjście sieci jest funkcją obecnego stanu ukrytego.

### Rozwijanie w Czasie (Unrolling)
Aby wytrenować sieć, "rozwijamy" ją w czasie. [cite_start]Tworzymy kopię komórki RNN dla każdego kroku $t$, tworząc głęboką strukturę, gdzie wejście $x_t$ wpływa na $h_t$, a $h_t$ wpływa na $h_{t+1}$ i wyjście $y_t$[cite: 18, 22].

### Wyzwanie: Problem Bitu Parzystości
Aby zrozumieć trudność w utrzymywaniu pamięci, rozważmy problem parzystości:
* [cite_start]**Zadanie:** Przewidzieć, czy ciąg bitów ma parzystą czy nieparzystą liczbę jedynek[cite: 195].
* **Wymaganie:** Sieć musi zakumulować logikę XOR dla całej sekwencji. [cite_start]Testuje to zdolność RNN do utrzymywania długoterminowych zależności [cite: 196-199].

---

## MODUŁ 3: Kryzys Stabilności Gradientu

Podczas treningu metodą wstecznej propagacji (Backpropagation Through Time), gradienty muszą przejść przez wiele kroków czasowych. [cite_start]Napotykamy tu dwa krytyczne problemy rządzone przez **normę spektralną** macierzy wag[cite: 33].

### 1. Znikające Gradienty (The Forgetting Problem)
Gdy pochodna $\frac{\partial h_{T}}{\partial h_{t}} \approx 0$:
* Sieć zapomina odległe informacje.
* [cite_start]Sygnał uczenia zanika wykładniczo, uniemożliwiając naukę długoterminowych zależności[cite: 28].
* Dzieje się tak, gdy norma spektralna wag $|w| [cite_start]< 1$ (dynamika liniowa dąży do zera)[cite: 33].

### 2. Eksplodujące Gradienty (The Instability Problem)
Gdy pochodna $\frac{\partial h_{T}}{\partial h_{t}}$ jest duża (lub $|w| > 1$):
* Gradienty rosną wykładniczo.
* [cite_start]Trening staje się niestabilny, wagi dywergują (rozbiegają się) i pojawiają się wartości NaN, niszcząc model[cite: 30, 239].

---

## MODUŁ 4: Architektura LSTM (Long Short-Term Memory)



LSTM to rozwiązanie problemu znikających gradientów. Jego sercem jest **Komórka Pamięci (Memory Cell)** i koncepcja **Constant Error Carousel**.

### Zachowanie Pamięci (Memory Preservation)
[cite_start]Kluczowy wgląd: Jeśli stan komórki $c_t$ jest równy $c_{t-1}$ (plus aktualizacje), to informacja jest perfekcyjnie zachowana[cite: 40].
* [cite_start]Gdy $\frac{\partial c_{T}}{\partial c_{t}} = 1$, gradienty przepływają przez sieć bez przeszkód[cite: 40].
* [cite_start]Pozwala to na przenoszenie informacji w nienaruszonym stanie przez wiele kroków czasowych [cite: 269-270].

### Mechanizm Bramkowania (Gating Mechanism)
[cite_start]LSTM kontroluje przepływ informacji za pomocą bramek, które selektywnie dopuszczają lub blokują sygnały [cite: 46-47]:
1.  [cite_start]**Input Gate ($i_t$):** Decyduje, co zapisać do pamięci[cite: 45].
2.  [cite_start]**Forget Gate ($f_t$):** Decyduje, co usunąć z pamięci[cite: 45].
3.  [cite_start]**Output Gate ($o_t$):** Decyduje, co ujawnić (wypuścić na wyjście)[cite: 46].

---

## MODUŁ 5: Logika Bramek i Warianty (Gate Logic & Variants)

### Decyzje Rozprzężone (Decoupled Decisions)
[cite_start]Bramki oddzielają decyzję "CZY zapisać informację" od samej treści "CO zapisać" [cite: 50-52].

**Szczegółowa logika:**
* [cite_start]**Input Gate:** Sigmoidalne wyjście $\in [0, 1]$ kontroluje, ile nowej informacji trafia do komórki[cite: 314].
* **Forget Gate:** Sigmoidalne wyjście kontroluje selektywne wymazywanie. [cite_start]Pozwala pozbyć się nieistotnych już informacji [cite: 318-319].

**Pełne równania aktualizacji LSTM:**
$$c_{t}=f_{t}\odot c_{t-1}+i_{t}\odot \tanh(W_{c}x_{t}+U_{c}h_{t-1})$$
$$h_{t}=o_{t}\odot \tanh(c_{t})$$
[cite_start]Użycie dodawania (zamiast mnożenia stanu przez macierz) oraz mnożenia element po elemencie ($\odot$) umożliwia stabilny przepływ gradientu [cite: 294-296].

### GRU: Uproszczona Alternatywa
[cite_start]Gated Recurrent Unit (GRU) to uproszczona wersja LSTM [cite: 63-64]:
* Łączy bramkę zapominania i wejściową w jedną **Bramkę Aktualizacji (Update Gate)**.
* [cite_start]Posiada tylko 2 bramki (Update i Reset) oraz brak osobnego stanu komórki[cite: 323].
* Jest szybsza w treningu i posiada mniej parametrów.

---

## MODUŁ 6: Optymalizacja i Stabilność (Optimization & Stability Hacks)

[cite_start]Zestaw narzędzi inżynierskich do stabilnego trenowania RNN ("The RNN Survival Kit")[cite: 341].

### 1. Rozwiązanie dla Eksplodujących Gradientów
**Gradient Clipping:** Jeśli norma wektora gradientu przekroczy próg, skalujemy go w dół. Zapobiega to niszczycielskim aktualizacjom wag. [cite_start]Zazwyczaj dotyczy to kilku procent kroków treningowych[cite: 34, 79].

### 2. Regularyzacja
Standardowy Dropout nie działa dobrze w pętlach rekurencyjnych. Stosujemy:
* [cite_start]**Recurrent Dropout (Gal's):** Ta sama maska wyłączonych neuronów jest stosowana we wszystkich krokach czasowych (połączenia wertykalne) [cite: 68, 70, 372-373].
* [cite_start]**Zoneout:** Losowo zachowujemy wartości poprzedniego stanu ukrytego zamiast je zerować[cite: 71, 375].
* [cite_start]**Weight Noise:** Dodawanie szumu do wag działa lepiej niż kara L2[cite: 72, 378].

### 3. Strategie Uczenia
* **Teacher Forcing:** Podajemy na wejście prawdziwą odpowiedź (ground truth) zamiast predykcji modelu. [cite_start]Przyspiesza to trening, ale wprowadza "exposure bias" [cite: 382-383].
* [cite_start]**Scheduled Sampling:** Stopniowe przechodzenie od Teacher Forcing do własnych predykcji modelu[cite: 82, 384].
* [cite_start]**Inicjalizacja:** Inicjalizacja ortogonalna działa bardzo dobrze dla LSTM i GRU[cite: 83, 389].

---

## MODUŁ 7: Nowoczesne Architektury i Benchmarki

### Zaawansowane Architektury
* **Bidirectional RNNs:** Przetwarzają sekwencję w przód i w tył, łącząc stany ukryte. [cite_start]Zapewnia to pełny kontekst (przeszłość i przyszłość) dla każdego punktu [cite: 88-89, 405].
* [cite_start]**Stacked RNNs:** Układanie warstw RNN jedna na drugiej dla uzyskania głębszych reprezentacji [cite: 90-91].
* [cite_start]**Tree/Recursive LSTMs:** Działają na strukturach drzewiastych, idealne do parsowania składniowego[cite: 92, 414].
* [cite_start]**PixelRNN:** Generowanie obrazów piksel po pikselu, traktując obraz jako sekwencję [cite: 423-424].

### Kontrowersja TCN (Temporal Convolutional Networks)
Sieci TCN z dylatowanymi splotami (dilated convolutions) często dorównują lub przewyższają RNN. [cite_start]Są prostsze, w pełni równoległe i nie mają problemu znikających gradientów[cite: 101, 433].

### Wyniki Benchmarków
[cite_start]Przy wystarczającym tuningu hiperparametrów i danych, **LSTM, GRU i Vanilla RNN osiągają zbliżoną wydajność** (~5 bitów/parametr)[cite: 99, 462]. [cite_start]Bramkowane jednostki (LSTM/GRU) wygrywają w zadaniach praktycznych przy ograniczonym budżecie na tuning[cite: 463].

---

## ZAKOŃCZENIE

### Kluczowe Wnioski (Key Takeaways)
1.  [cite_start]**Stan Ukryty:** RNN wprowadziły koncepcję utrzymywania wewnętrznego stanu w czasie, co umożliwiło modelowanie sekwencyjne[cite: 133].
2.  [cite_start]**Rewolucja Bramek:** Bramki oddzieliły "jeśli" od "co", co znalazło zastosowanie w architekturach takich jak Highway Networks czy WaveNet[cite: 135].
3.  [cite_start]**Innowacje Treningowe:** Techniki takie jak Gradient Clipping i specjalizowana normalizacja (LayerNorm) umożliwiły stabilny trening z większymi współczynnikami uczenia[cite: 137].

### Przyszłość Modelowania Sekwencyjnego
Choć Transformery zdominowały ostatnie lata, debata trwa. [cite_start]RNN pozostają istotne w systemach o ograniczonych zasobach pamięci, uczeniu online i przetwarzaniu strumieniowym[cite: 489]. [cite_start]Najlepsza architektura zależy od problemu: latencji, pamięci, rozmiaru danych i struktury zadania[cite: 490].
