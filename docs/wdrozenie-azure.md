# Wdrożenie AirQ na Microsoft Azure (prosto z GitHuba + Azure Email)

Najszybszy sposób: w **Azure Cloud Shell** klonujesz repozytorium i uruchamiasz jeden skrypt `deploy-azure.sh`.

Skrypt automatycznie stawia w Twojej subskrypcji Azure:
- **Azure Container Registry (ACR)** i buduje obraz `Dockerfile.azure` **prosto w chmurze** (`az acr build` — bez wysyłania gigabajtów z Twojego łącza),
- **Azure Communication Services (Email)** z darmową domeną `DoNotReply@<id>.azurecomm.net` i od razu podpina wysyłkę codziennych prognoz oraz weryfikacji e-mail,
- **Azure Files** podmontowane pod `/app/data` (z opcją `nobrl` pod SQLite, żeby konta przeżywały restarty),
- **Azure Container Apps** (1 replika, non-root `uid=10001`, port `8080`, darmowy HTTPS, `--logs-destination none`, domyślnie region `polandcentral`).

---

## Krok 0 (raz, opcjonalny): Udostępnienie modeli ML przez GitHub Release

Duże pliki modeli (`daily_ensemble.joblib` 113 MB, `hourly_nowcast.joblib` 21 MB) nie leżą w historii Gita, ale można je bezpłatnie dodać do **GitHub Release** (limit 2 GB na plik):

1. Na komputerze z działającym lokalnie Dockerem skopiuj oba pliki na Pulpit / do folderu roboczego:
   ```powershell
   docker cp airq2-backend:/app/data/models/daily_ensemble.joblib .\daily_ensemble.joblib
   docker cp airq2-backend:/app/data/models/hourly_nowcast.joblib .\hourly_nowcast.joblib
   ```
2. Na GitHubie otwórz **Releases → Draft a new release**, wpisz tag **`models-v1`**, przeciągnij oba pliki `.joblib` jako *Assets* i kliknij **Publish release**.

Od tego momentu `deploy-azure.sh` sam wykryje release `models-v1` i wbuduje oba modele w obraz podczas `az acr build` w chmurze. *(Alternatywnie możesz wrzucić te dwa pliki później do udziału Azure Files `airq-data/models/` w portalu Azure — aplikacja podczyta je od razu bez restartu.)*

---

## Krok 1: Uruchomienie w Azure Cloud Shell (Bash)

Otwórz **Azure Cloud Shell (Bash)** w portalu Azure i uruchom:

```bash
git clone https://github.com/serafineek/Air-Quality-Predictor.git
cd Air-Quality-Predictor
ADMIN_EMAILS="twoj@email.pl" bash deploy-azure.sh
```

Po ok. 5–8 minutach skrypt wyświetli:
- gotowy adres HTTPS (`https://airq.<sufiks>.polandcentral.azurecontainerapps.io`),
- adres nadawcy maili z Azure (`DoNotReply@<guid>.azurecomm.net`),
- gotowe rekordy DNS (`TXT` i `CNAME`) oraz komendę do podpięcia własnej subdomeny.

### Pierwsze logowanie
1. Wejdź na wygenerowany adres HTTPS i otwórz `/register`.
2. Zarejestruj swoje pierwsze konto — pierwsze konto w pustej bazie automatycznie otrzymuje rolę **Administratora**.
3. W zakładce *Profil* sprawdź sekcję *Wysyłka alertów (administrator)* — powinna pokazywać `Poczta w ENV: Azure Communication Services` oraz `Wysyłka aktywna: tak`.

---

## Krok 2 (opcjonalny): Podpięcie własnej domeny (np. `airq.tenmc.pl`)

Skrypt na końcu wypisze dokładny kod weryfikacyjny `TXT` i cel `CNAME`. Dodaj oba rekordy u swojego operatora DNS:

| Typ | Nazwa / Host | Wartość |
|---|---|---|
| `TXT` | `asuid.airq` | `<kod z wyjścia skryptu>` |
| `CNAME` | `airq` | `<adres *.azurecontainerapps.io>` *(na Cloudflare: **DNS only / szara chmurka**)* |

Po 1–2 minutach sprawdź propagację i podepnij certyfikat HTTPS:

```bash
dig +short TXT asuid.airq.tenmc.pl
dig +short CNAME airq.tenmc.pl
```

Gdy `dig` zwróci oba rekordy, uruchom 3 komendy wypisane na końcu przez `deploy-azure.sh`.

---

## Aktualizacja aplikacji po zmianach w repo

W Azure Cloud Shell wystarczy:

```bash
cd ~/Air-Quality-Predictor
git pull
ADMIN_EMAILS="twoj@email.pl" bash deploy-azure.sh
```

Skrypt jest idempotentny: zachowa istniejący Storage Account, bazę SQLite, `SECRET_KEY` i usługę Azure Email, zbuduje nowy obraz w ACR i zaktualizuje kontener bez utraty użytkowników.

---

## Alternatywa: wysłanie lokalnego obrazu `airq-azure:latest`

Jeśli masz już zbudowany lokalnie obraz `airq-azure:latest` z wbudowanymi modelami:

```bash
az acr login --name <twoj-acr>
docker tag airq-azure:latest <twoj-acr>.azurecr.io/airq:latest
docker push <twoj-acr>.azurecr.io/airq:latest
```
