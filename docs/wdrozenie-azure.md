# Wdrożenie AirQ na Microsoft Azure (Container Apps / App Service)

Obraz `Dockerfile.azure` łączy w **jednym kontenerze non-root (port `8080`)**:
- zbudowany frontend (React + Vite),
- backend FastAPI z pełnymi nagłówkami bezpieczeństwa (CSP, `X-Frame-Options`, `nosniff`, `no-store` na `/api/*`),
- wbudowane produkcyjne modele ML (`daily_ensemble.joblib` i `hourly_nowcast.joblib`),
- sondę zdrowia `/healthz`.

Azure zapewnia automatyczny HTTPS (TLS) z darmową domeną `*.azurecontainerapps.io` lub własną domeną.

---

## 1. Zbudowanie obrazu lokalnie (z modelami z wolumenu Dockera)

Jeśli masz już zbudowany obraz `airq-azure:latest` lokalnie w Docker Desktop, przejdź od razu do kroku 2.

Aby zbudować obraz ręcznie z modelami skopiowanymi z wolumenu `airq-nowy_backend-data`:

```bash
mkdir -p .azure-models
docker cp airq2-backend:/app/data/models/daily_ensemble.joblib .azure-models/
docker cp airq2-backend:/app/data/models/hourly_nowcast.joblib .azure-models/
docker build -f Dockerfile.azure -t airq-azure:latest .
```

*(Katalog `.azure-models/` jest w `.gitignore` — duże pliki `.joblib` nie trafią do Gita, ale znajdą się w gotowym obrazie Docker.)*

---

## 2. Wypchnięcie obrazu do Azure Container Registry (ACR)

Wymagane: [Azure CLI](https://learn.microsoft.com/cli/azure/) (`az`).

```bash
az login

# Parametry (zmień ACR_NAME na unikalną nazwę małymi literami, bez myślników)
RG="airq-rg"
LOC="polandcentral"
ACR="airqregistry123"

az group create --name $RG --location $LOC
az acr create --resource-group $RG --name $ACR --sku Basic --admin-enabled true
az acr login --name $ACR

docker tag airq-azure:latest "$ACR.azurecr.io/airq:latest"
docker push "$ACR.azurecr.io/airq:latest"
```

---

## 3. Uruchomienie na Azure Container Apps (zalecane — najtaniej / Azure for Students)

Wygeneruj losowy klucz JWT (min. 32 znaki — w `ENV=production` aplikacja nie wystartuje ze słabym kluczem):

```bash
SECRET_KEY=$(openssl rand -hex 32)
```

Utwórz środowisko i uruchom kontener:

```bash
az containerapp env create --name airq-env --resource-group $RG --location $LOC

az containerapp create \
  --name airq-app \
  --resource-group $RG \
  --environment airq-env \
  --image "$ACR.azurecr.io/airq:latest" \
  --registry-server "$ACR.azurecr.io" \
  --target-port 8080 \
  --ingress external \
  --cpu 1.0 --memory 2.0Gi \
  --min-replicas 1 --max-replicas 1 \
  --secrets "jwt-secret=$SECRET_KEY" \
  --env-vars \
    ENV=production \
    SECRET_KEY=secretref:jwt-secret \
    APP_URL="https://airq-app.<twoj-sufiks>.polandcentral.azurecontainerapps.io" \
    CORS_ORIGINS="https://airq-app.<twoj-sufiks>.polandcentral.azurecontainerapps.io" \
    ADMIN_EMAILS="twoj@email.pl" \
    RETRAIN_ENABLED=false
```

> **Ważne o trwałości bazy SQLite:** przy `--min-replicas 1 --max-replicas 1` aplikacja działa w 1 instancji (SQLite wymaga 1 repliki). Aby konta użytkowników przetrwały aktualizację rewizji/restart kontenera, podepnij udział **Azure Files** pod `/app/data` (w portalu Azure: *Container App → Containers → Volume mounts → `/app/data`* lub `az containerapp env storage set`).

### Po pierwszym uruchomieniu
1. Skopiuj finalny adres URL z wyjścia polecenia (`fqdn`) i zaktualizuj `APP_URL` oraz `CORS_ORIGINS` (żeby linki w e-mailach wskazywały dokładnie Twój adres HTTPS).
2. Sprawdź `https://<twoj-adres>/healthz` — powinno zwrócić `{"status":"ok",...}`.
3. Zarejestruj swoje pierwsze konto — pierwsze konto w pustej bazie zostaje administratorem.

---

## 4. Alternatywa: Azure App Service (Web App for Containers)

Jeśli wolisz klasyczny App Service (np. plan Linux B1):
1. W portalu Azure utwórz **Web App** → *Publish: Container* → wskaż obraz `$ACR.azurecr.io/airq:latest`.
2. W *Settings → Environment variables* ustaw:
   - `WEBSITES_PORT=8080`
   - `WEBSITES_ENABLE_APP_SERVICE_STORAGE=true`
   - `DATABASE_URL=sqlite:////home/data/air_quality.db`
   - `MODELS_DIR=/home/data/models`
   - `ENV=production`
   - `SECRET_KEY=<64 znaki hex>`
   - `APP_URL=https://<twoja-aplikacja>.azurewebsites.net`
   - `CORS_ORIGINS=https://<twoja-aplikacja>.azurewebsites.net`
3. W *Health check* ustaw ścieżkę `/healthz`.

---

## 5. Opcjonalne włączenie powiadomień e-mail (SMTP)

Dodaj w zmiennych środowiskowych (najlepiej jako *Secrets* w Azure):

```env
SMTP_HOST=smtp-relay.brevo.com
SMTP_PORT=587
SMTP_SECURITY=starttls
SMTP_USER=...
SMTP_PASSWORD=...
SMTP_FROM=AirQ <powiadomienia@twoja-domena.pl>
NOTIFY_SEND_ENABLED=true
```
