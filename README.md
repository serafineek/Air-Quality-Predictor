# AirQ – inteligentny system prognozowania jakości powietrza i smogu

Mateusz Serafin, 134969. Projekt na zajęcia ISI.

Aplikacja webowa, która pobiera dane pogodowe i o jakości powietrza z Open-Meteo, uczy modele
klasyfikacyjne przewidujące poziom smogu (**Dobry / Umiarkowany / Niebezpieczny**) i wyjaśnia, jakie
czynniki pogodowe wpływają na wynik.

## Co potrafi

- **Stan powietrza na żywo** dla miejscowości albo punktu z mapy (PM2.5, PM10, AQI, pogoda).
- **Mapa Polski** ze stolicami województw: przy każdym mieście PM2.5 i PM10, po najechaniu także
  NO₂, ozon i AQI; kliknięcie przełącza widok na to miasto.
- **Prognoza krótkoterminowa (+1 h, +3 h, +6 h) oraz 5-dniowa**: zespół godzinowy (92,6% na +1 h, 85,2% na +3 h, 81,0% na +6 h) oraz dwugałęziowy zespół dobowy Adaptive-CAMS + Pogoda/GIOŚ (86,2% na dzień +1, 81,9% średnio na dni 1–5).
- **Historia**: porównanie PM2.5 rok do roku (średnie, percentyle, dni ponad normę, przebieg roku,
  pora doby, dzień tygodnia, sezon grzewczy, trend).
- **Korelacje**: Pearson i Spearman z PM2.5, wykresy punktowe, zależność od wiatru i temperatury,
  macierz korelacji.
- **Modele** uczone na 3 latach danych godzinowych (22 cechy): XGBoost, LightGBM, Gradient Boosting
  (histogramowy), sieć neuronowa MLP i stacking (las + boosting + sieć). Random Forest, klasyczny
  boosting i drzewo decyzyjne służą jako punkty odniesienia.
  Parametry ustawiane w interfejsie, trening w tle z paskiem postępu.
- **Ocena**: podział chronologiczny (nauka na starszych latach, test na najnowszym roku), czasowa
  walidacja krzyżowa, Accuracy, Balanced accuracy, Precision, Recall, F1, AUC, macierz pomyłek,
  krzywe ROC, wyniki per klasa, stabilność w oknach i miesiącach, ważność cech (permutacyjna) oraz
  porównanie z zgadywaniem najczęstszej klasy.
- **SHAP**: wykres podsumowujący (summary plot) w zakładce Modele oraz wykres siłowy (force plot)
  dla pojedynczego przypadku w zakładce Analiza, obok prostszego wyjaśnienia grupami cech.
- **Pliki CSV** (zakładka Pliki CSV): masowa klasyfikacja wielu wierszy z pliku, pobieranie wyników
  i szablonu jako CSV, a w zakładce Modele trening na własnym pliku godzinowym (kolumny `time`,
  `temperature`, `humidity`, `wind_speed`, `pressure`, `pm2_5`) oraz eksport tabeli metryk.
- **Analiza pojedynczego przypadku** z wyjaśnieniem wpływu grup cech (podmiana na medianę).
- **Powiadomienia e-mail**: po ustawieniu ulubionego miasta rano (pogoda na dziś) lub wieczorem
  (pogoda na jutro) przychodzi prognoza i porady (maseczka, unikanie wysiłku, wietrzenie).
- Konta (JWT), zmiana hasła, jasny i ciemny motyw.

## Jak działają modele

- **Dane:** wieloletnie pomiary stacyjne GIOŚ (2016–2024, 6 miast) połączone z pogodą ERA5 i prognozą CAMS (Open-Meteo).
- **Etykieta:** PM2.5 ≤ 15 Dobry, 15–35 Umiarkowany, > 35 Niebezpieczny.
- **Dwa produkcyjne zespoły modeli:**
  - **Krótkoterminowy godzinowy (`+1 h`, `+3 h`, `+6 h`)** — LightGBM + regresja przyrostów `log1p(PM2.5)` z kalibrowanym CDF + XGBoost + HistGB. Na czystym teście 2024 (luka 7 dni): **92,6% (+1 h)**, **85,2% (+3 h)**, **81,0% (+6 h)** (binarna `>15 µg/m³`: **94,2% / 88,6% / 85,4%**).
  - **Dobowy (1–5 dni)** — dwugałęziowy zespół łączący gałąź **Adaptive-CAMS** (21-dniowy przyczynowy debiasing + szum CAMS w treningu) z niezależną gałęzią **Pogoda+GIOŚ** (automatyczny fallback przy braku CAMS). Na czystym teście 2024: **81,9% średnio** (**86,2% na dzień +1**, każdy z 5 dni >80%, `log_loss = 0,43`, binarna `>15 µg/m³`: **86,0%**).
- **Wyjaśnianie:** wartości SHAP (algorytm permutacyjny) oraz analiza wpływu grup cech w zakładce **Modele → Analiza**.

## Role: gość, użytkownik i administrator

- **Gość (bez konta)** widzi stan powietrza, mapę, prognozę 10 dni i Historię. Logowanie nie jest potrzebne.
- **Konto** zakłada się tylko po to, by dostawać prognozę e-mailem. Po rejestracji aplikacja otwiera Profil,
  gdzie wybierasz domyślne miasto oraz porę przypomnień (rano lub wieczorem).

- **Administrator** ma dostęp do zakładek **Dane i historia** (historia PM2.5 + korelacje) oraz **Modele** (skuteczność, analiza pojedynczego przypadku, klasyfikacja CSV i trening).
  Administratorem zostaje pierwsze zarejestrowane konto. Dodatkowych administratorów wskazuje
  zmienna `ADMIN_EMAILS` w pliku `.env` (adresy po przecinku, np. `ADMIN_EMAILS=ja@gmail.com`).
  Jeśli baza już istnieje i nikt nie jest adminem, rolę dostaje najstarsze konto.
- **Użytkownik** ma to co gość oraz Profil (domyślne miasto, powiadomienia e-mail). Prognoza i maile korzystają z modeli, które wytrenował administrator.
  Zmiana roli wymaga ponownego uruchomienia aplikacji.

## Powiadomienia e-mail (SMTP)

Bez konfiguracji działa podgląd wiadomości, ale nic się nie wysyła. Utwórz plik `.env` obok
`docker-compose.yml`, np. dla Gmaila (hasło aplikacji, nie zwykłe hasło):

```
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=twoj@gmail.com
SMTP_PASSWORD=haslo-aplikacji
SMTP_FROM=twoj@gmail.com
```

Wysyłka: domyślnie rano 7:00 i wieczorem 18:00 czasu polskiego. Zmienisz to w tym samym pliku
`.env`, np. `NOTIFY_MORNING_HOUR=6` (po zmianie `docker compose up -d`). Aplikacja musi działać
o tej porze, czyli komputer z Dockerem nie może być wyłączony. Przycisk „Wyślij teraz” w profilu pozwala sprawdzić konfigurację.

## Uruchomienie w Dockerze

```
docker compose up --build
```

- Aplikacja: http://localhost:6767
- Dokumentacja API: http://localhost:8001/docs

Porty 6767 i 8001 wybrano tak, żeby nie kolidowały z innymi uruchomionymi wersjami projektu.
Dane (SQLite i zapisane modele) trzymane są w wolumenie Dockera i przeżywają restart.

Dodatkowe poradniki:
- Wdrożenie na Microsoft Azure jedną komendą (Azure Cloud Shell + Azure Email + modele ML): `docs/wdrozenie-azure.md`
  ```bash
  curl -fsSL https://raw.githubusercontent.com/serafineek/Air-Quality-Predictor/main/deploy-azure.sh | bash
  ```
- Wdrożenie publiczne na VPS (HTTPS/Caddy, `ENV=production`, backup SQLite): `docs/wdrozenie-produkcja.md`
- Konfiguracja powiadomień e-mail (SMTP / Azure Email): `docs/powiadomienia-email-smtp.md`

## Uruchomienie bez Dockera (VS Code / PyCharm)

Backend (Python 3.11 lub 3.12):

```
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend:

```
cd frontend
npm install
npm run dev
```

Frontend działa na http://localhost:3000, a zapytania `/api` przekazuje do backendu na porcie 8000.

## Struktura

```
backend/app
  routers/     air, ml (trening w tle, predykcja), data (historia, korelacje), user, auth, geo
  services/    openmeteo, air_quality, ml, forecast, model_store, auth
  models/      User, TrainingRun (SQLAlchemy)
  schemas/     modele Pydantic
frontend/src
  pages/       Dashboard, Models, Analysis, Profile, Login, Register
  components/  ForecastStrip, CityMap, CitySearch, AirScale, BarList, Navbar, Footer, ...
  lib/         wspólne etykiety, formatowanie i opisy pogody
```

## Źródła danych

Open-Meteo (pogoda, jakość powietrza CAMS), OpenStreetMap i Nominatim (mapa w profilu, nazwy miejsc),
granice województw: repozytorium ppatrzyk/polska-geojson (dane z Państwowego Rejestru Granic).

## Trening na kilku miastach

Plik CSV może mieć dodatkową kolumnę `city` (albo `miasto`). Każde miasto musi mieć własną godzinową serię; cechy są liczone osobno dla każdego miasta, a podział na część uczącą i testową jest chronologiczny dla całości. Skrypt `tools/build_training_csv.py` buduje CSV z danych GIOŚ i Open-Meteo. Pliki nad 1 MB wymagają `client_max_body_size` w nginx (ustawione na 40 MB).

Cechy modelu to m.in. pogoda z kilku ostatnich dób (średnie, minima, godziny bezwietrzne i mroźne) oraz położenie (kolumny `latitude`, `longitude`; przy treningu z Open-Meteo wstawiane automatycznie).

## Pomiary z poprzednich dni (dziś i jutro)

Prognoza na dziś i jutro korzysta z ostatnich pomiarów PM2.5 z najbliższej stacji GIOŚ (publiczne API, do 40 km, bez klucza). Model uczy się na mieszance godzin z historią i bez niej, więc dni 3–10 oceniane są samą pogodą. W panelu Modele widać obie wersje trafności. Gdy w pobliżu nie ma stacji albo API nie odpowiada, prognoza działa jak wcześniej.

## Stały zestaw modeli i douczanie

Trening nie ma już wyboru algorytmów ani parametrów. Za każdym razem uczy się ten sam zestaw
(XGBoost, LightGBM, Gradient Boosting histogramowy, Random Forest, sieć neuronowa, drzewo decyzyjne)
z parametrami dostrojonymi na pomiarach GIOŚ (`PARAM_SPECS` w `backend/app/services/ml.py`).
Najlepszy model wybiera się sam.

Plik CSV, na którym administrator ostatnio trenował, zostaje na serwerze jako baza. Co 12 godzin
aplikacja zbiera świeże pomiary PM2.5 ze stacji GIOŚ dla miast z bazy (potrzebne kolumny `city`,
`latitude`, `longitude`), a co `RETRAIN_DAYS` dni (domyślnie 7) dokłada do nich pogodę z Open-Meteo,
uczy modele od nowa i zapisuje powiększoną bazę. Przycisk „Douczaj teraz" w zakładce Modele robi to od
ręki. Wyłączenie: `RETRAIN_ENABLED=false`. Dane leżą w wolumenie `backend-data`
(`base_training.csv`, `observations.csv`).

## Dodatkowe dane (warstwa mieszania, promieniowanie, NO₂, PM10)

Model używa też wysokości warstwy mieszania i promieniowania słonecznego (Open-Meteo) oraz
NO₂ i PM10 z poprzednich dni (GIOŚ). Opcjonalne kolumny w CSV: `boundary_layer_height`,
`shortwave_radiation`, `no2`, `pm10`. Braki uzupełniane są medianą.
Pomiar na danych testowych: te cechy nie poprawiły wyniku w sposób mierzalny (zmiana w granicach ±0,3 pkt).
