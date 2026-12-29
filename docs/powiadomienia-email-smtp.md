# Powiadomienia e-mail (SMTP)

Aplikacja potrafi wysyłać codzienny e-mail z prognozą jakości powietrza dla zapisanego miasta (rano na dziś lub wieczorem na jutro). Bez konfiguracji SMTP działa podgląd wiadomości w Profilu, ale nic nie jest wysyłane.

## 1. Plik `.env`

Skopiuj `.env.example` jako `.env` obok `docker-compose.yml` i uzupełnij dane serwera pocztowego.

### Przykład: Gmail (Hasło aplikacji)

Gmail nie przyjmuje zwykłego hasła do konta — wymagana jest weryfikacja dwuetapowa (2FA) i wygenerowanie **Hasła aplikacji** w ustawieniach konta Google (*Bezpieczeństwo → Hasła do aplikacji*):

```env
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_SECURITY=starttls
SMTP_USER=twoj.adres@gmail.com
SMTP_PASSWORD=xxxx xxxx xxxx xxxx
SMTP_FROM=twoj.adres@gmail.com

NOTIFY_SEND_ENABLED=true
NOTIFY_MORNING_HOUR=7
NOTIFY_EVENING_HOUR=18
APP_URL=http://localhost:6767
```

Dla serwerów wymagających szyfrowania SSL od startu użyj `SMTP_PORT=465` oraz `SMTP_SECURITY=ssl`.

## 2. Uruchomienie i test

1. Zrestartuj kontenery, aby wczytać `.env`:
   ```bash
   docker compose up -d
   ```
2. Zaloguj się jako administrator, otwórz **Profil** i sprawdź w sekcji **Wysyłka alertów (administrator)**, że `SMTP w ENV` = `skonfigurowane` oraz `Wysyłka aktywna` = `tak` (możesz też przełączać wysyłkę przyciskiem bez edycji `.env`).
3. Zapisz ulubione miasto, włącz powiadomienia i kliknij **Wyślij teraz**, żeby przetestować dostarczenie wiadomości.

> Plik `.env` jest wpisany w `.gitignore` — nigdy nie commituj haseł SMTP do repozytorium.
