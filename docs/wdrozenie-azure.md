# Wdrożenie AirQ na Microsoft Azure (jedna komenda)

Otwórz **Azure Cloud Shell (Bash)** w portalu Azure i wklej jedną komendę:

```bash
curl -fsSL https://raw.githubusercontent.com/serafineek/Air-Quality-Predictor/main/deploy-azure.sh | bash
```

Nic więcej nie trzeba robić ręcznie — skrypt sam:
1. Pobiera kod repozytorium **razem z oboma wytrenowanymi modelami ML** (`daily_ensemble.joblib` i `hourly_nowcast.joblib`, weryfikowanymi sumą SHA-256).
2. Stawia **Azure Container Registry (ACR)** i buduje gotowy obraz produkcyjny `Dockerfile.azure` w chmurze Azure (`az acr build`).
3. Konfiguruje **Azure Communication Services (Email)** z darmową domeną `DoNotReply@<id>.azurecomm.net` i podpina wysyłkę weryfikacji kont oraz codziennych prognoz e-mail.
4. Tworzy trwały udział **Azure Files** pod `/app/data` (SQLite z opcjami `nobrl`, `uid=10001`, `SQLITE_JOURNAL_MODE=DELETE`), żeby konta użytkowników przeżywały restarty i aktualizacje.
5. Uruchamia **Azure Container Apps** (1 replika, non-root `uid=10001`, port `8080`, darmowy certyfikat HTTPS, `--logs-destination none`, domyślny region `polandcentral`) i sprawdza `/healthz`.

Po ~5–8 minutach na ekranie pojawi się gotowy link `https://airq.<sufiks>.polandcentral.azurecontainerapps.io`.

---

## Pierwsze logowanie

1. Otwórz wyświetlony adres HTTPS i przejdź do `/register`.
2. Załóż swoje pierwsze konto — **pierwsze konto w pustej bazie automatycznie otrzymuje rolę Administratora**.
3. W *Profilu* w sekcji *Wysyłka alertów (administrator)* zobaczysz `Poczta w ENV: Azure Communication Services` oraz `Wysyłka aktywna: tak`.

---

## Aktualizacja aplikacji po zmianach w GitHubie

Wklej ponownie tę samą jedną komendę w Azure Cloud Shell:

```bash
curl -fsSL https://raw.githubusercontent.com/serafineek/Air-Quality-Predictor/main/deploy-azure.sh | bash
```

Skrypt zachowuje istniejącą bazę SQLite, `SECRET_KEY`, usługę Azure Email oraz podpiętą domenę, buduje nowy obraz w ACR i aktualizuje kontener bez utraty danych.

---

## Opcjonalnie: podpięcie własnej domeny (np. `airq.tenmc.pl`)

Skrypt na końcu wypisze dokładną wartość rekordu `TXT` i cel `CNAME`. Dodaj oba rekordy u swojego operatora DNS:

| Typ | Nazwa / Host | Wartość |
|---|---|---|
| `TXT` | `asuid.airq` | `<kod z wyjścia skryptu>` |
| `CNAME` | `airq` | `<adres *.azurecontainerapps.io>` *(na Cloudflare: **DNS only / szara chmurka**)* |

Po 1–2 minutach sprawdź propagację (`dig +short TXT asuid.airq.tenmc.pl`) i wklej 3-liniową komendę wypisaną na końcu przez skrypt.
