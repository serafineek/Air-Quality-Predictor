# Wdrożenie AirQ na Microsoft Azure (jedna komenda)

Obraz Docker `ghcr.io/serafineek/air-quality-predictor:latest` (frontend + backend + oba wytrenowane modele ML) buduje się automatycznie przez **GitHub Actions** przy każdym pushu na `main` — dzięki temu wdrożenie na Azure **nie wymaga płatnego ACR ani ACR Tasks** (działa również na subskrypcjach **Azure for Students**).

## Wdrożenie w Azure Cloud Shell (Bash)

Otwórz https://shell.azure.com (**Bash**) i wklej:

```bash
curl -fsSL https://raw.githubusercontent.com/serafineek/Air-Quality-Predictor/main/deploy-azure.sh | bash
```

*(Jeśli to pierwsze uruchomienie po publikacji obrazu na GHCR, raz na zawsze ustaw widoczność pakietu na **Public** w `https://github.com/users/serafineek/packages/container/air-quality-predictor/settings`.)*

Skrypt sam:
1. Wykrywa dozwolone regiony Twojej subskrypcji (zgodnie z polityką Azure for Students).
2. Stawia trwały udział **Azure Files** pod `/app/data` (SQLite z `uid=10001`, `nobrl`, `SQLITE_JOURNAL_MODE=DELETE`).
3. Konfiguruje **Azure Communication Services (Email)** z darmową domeną `DoNotReply@<id>.azurecomm.net`.
4. Uruchamia **Azure Container Apps** na publicznym obrazie `ghcr.io/serafineek/air-quality-predictor:latest` (darmowy HTTPS, non-root, `--logs-destination none`) i weryfikuje `/healthz`.

---

## Pierwsze logowanie

1. Otwórz wyświetlony adres `https://airq...azurecontainerapps.io/register`.
2. Załóż swoje pierwsze konto — **pierwsze konto w pustej bazie automatycznie otrzymuje rolę Administratora**.
3. W *Profilu* w sekcji *Wysyłka alertów (administrator)* zobaczysz `Poczta w ENV: Azure Communication Services` oraz `Wysyłka aktywna: tak`.

---

## Aktualizacja aplikacji po zmianach w GitHubie

Po wypchnięciu zmian na `main` poczekaj ~2 min na zielony build w zakładce **Actions**, a potem wklej ponownie tę samą jedną komendę w Azure Cloud Shell — baza, `SECRET_KEY`, Azure Email i podpięta domena zostaną zachowane.
