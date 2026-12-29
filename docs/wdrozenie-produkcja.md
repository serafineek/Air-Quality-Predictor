# Wdrożenie AirQ na publicznym serwerze (VPS + HTTPS)

Krótka checklista do wystawienia aplikacji w internecie w sposób bezpieczny dla użytkowników.

## 1. Wymagania na serwerze

- Dowolny VPS z Linuxem (np. 2 vCPU, 2 GB RAM, 20 GB dysku).
- Domena z rekordem `A` wskazującym na IP serwera.
- Zainstalowany Docker (z wtyczką `docker compose`) oraz `caddy` (automatyczny HTTPS).

## 2. Konfiguracja pliku `.env`

Skopiuj `.env.example` do `.env` obok `docker-compose.yml` i uzupełnij wartości:

```bash
cp .env.example .env
openssl rand -hex 32
```

Kluczowe zmienne w `.env` na produkcji:

```env
ENV=production
SECRET_KEY=<wklej wynik openssl rand -hex 32>
APP_URL=https://airq.twoja-domena.pl
CORS_ORIGINS=https://airq.twoja-domena.pl
ADMIN_EMAILS=twoj@email.pl

# Poczta SMTP (dla większej liczby użytkowników użyj Brevo / Resend / Mailgun zamiast prywatnego Gmaila)
SMTP_HOST=smtp-relay.brevo.com
SMTP_PORT=587
SMTP_SECURITY=starttls
SMTP_USER=...
SMTP_PASSWORD=...
SMTP_FROM=AirQ <powiadomienia@twoja-domena.pl>
NOTIFY_SEND_ENABLED=true
```

> **Ważne:** `ENV=production` wyłącza publiczną dokumentację `/docs` i `/openapi.json`, a stały `SECRET_KEY` zapobiega wylogowaniu użytkowników po restarcie kontenera.

## 3. Uruchomienie aplikacji (tryb produkcyjny)

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```

Nakładka `docker-compose.prod.yml`:
- chowa port backendu (`8001`) — cały ruch idzie wyłącznie przez Nginx (`/api/`),
- wystawia frontend tylko na `127.0.0.1:6767` (niewidoczny z zewnątrz bez reverse proxy),
- włącza healthcheck backendu.

### Pierwsze uruchomienie modeli produkcyjnych

Jeśli przenosisz aplikację na nowy serwer bez starego wolumenu `backend-data`, skopiuj na wolumen pliki wytrenowanych modeli (`daily_ensemble.joblib` i `hourly_nowcast.joblib`) do `/app/data/models/` albo uruchom skrypty treningowe w kontenerze backendu.

## 4. HTTPS przez Caddy

Skopiuj `Caddyfile.example` do `/etc/caddy/Caddyfile`, podmień domenę i przeładuj:

```bash
sudo cp Caddyfile.example /etc/caddy/Caddyfile
sudo nano /etc/caddy/Caddyfile
sudo systemctl reload caddy
```

Caddy sam pobierze i będzie odnawiał certyfikat TLS z Let's Encrypt. Pamiętaj o otwarciu w firewallu wyłącznie portów `22`, `80` i `443` (np. `ufw allow 22,80,443/tcp && ufw enable`).

## 5. Kopia zapasowa bazy SQLite

Baza działa w trybie `WAL` w wolumenie `backend-data` (`/app/data/air_quality.db`). Bezpieczny backup (bez ryzyka uszkodzenia otwartej bazy) można dodać do `crontab -e`:

```cron
0 3 * * * docker exec airq2-backend python -c "import sqlite3; s=sqlite3.connect('/app/data/air_quality.db'); d=sqlite3.connect('/app/data/backup.db'); s.backup(d); d.close(); s.close()"
```

## 6. Co aplikacja zapewnia automatycznie

- **Limity zapytań (rate limiting)** na logowanie, rejestrację, weryfikację e-mail, wysyłkę testową oraz endpointy pogodowe/geokodowania.
- **Potwierdzanie adresu e-mail (double opt-in)** — użytkownicy (poza adminem) muszą kliknąć link potwierdzający zanim włączą wysyłkę powiadomień.
- **Usuwanie konta** — w zakładce *Profil* każdy użytkownik może trwale usunąć swoje konto i dane.
- **Ograniczony cache w RAM** dla GIOŚ i Open-Meteo oraz nagłówki bezpieczeństwa HTTP w Nginxie.
