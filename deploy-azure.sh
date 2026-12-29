#!/usr/bin/env bash
# Jedno-komendowe wdrożenie AirQ na Microsoft Azure (Azure Cloud Shell / Linux / macOS)
# Stawia: Container App (HTTPS, port 8080) + ACR build z repo + Azure Files (SQLite) + Azure Email (ACS).
#
# Użycie w Azure Cloud Shell:
#   git clone https://github.com/serafineek/Air-Quality-Predictor.git
#   cd Air-Quality-Predictor
#   ADMIN_EMAILS="twoj@email.pl" bash deploy-azure.sh
#
# Opcjonalne zmienne:
#   RG="airq-rg"               - nazwa grupy zasobów
#   APP_NAME="airq"            - nazwa Container App
#   LOCATION="polandcentral"   - preferowany region (fallback na swedencentral/westeurope/northeurope)
#   ADMIN_EMAILS=""            - e-mail(e) admina po przecinku
#   CUSTOM_DOMAIN=""           - np. airq.tenmc.pl (skrypt wypisze gotowe rekordy DNS TXT/CNAME)
#   MODELS_URL="..."           - URL katalogu z daily_ensemble.joblib i hourly_nowcast.joblib (np. GitHub Release)

set -euo pipefail

RG="${RG:-airq-rg}"
APP_NAME="${APP_NAME:-airq}"
PREFERRED_LOC="${LOCATION:-polandcentral}"
ADMIN_EMAILS="${ADMIN_EMAILS:-}"
CUSTOM_DOMAIN="${CUSTOM_DOMAIN:-}"
MODELS_URL="${MODELS_URL:-https://github.com/serafineek/Air-Quality-Predictor/releases/download/models-v1}"

# Deterministyczny sufiks na bazie ID subskrypcji (unikalne nazwy ACR / Storage, idempotentny re-deploy)
SUB_ID="$(az account show --query id -o tsv)"
SUFFIX="$(printf '%s' "$SUB_ID-$RG" | sha256sum | cut -c1-8)"
ACR_NAME="airqacr${SUFFIX}"
STG_NAME="airqstg${SUFFIX}"
SHARE_NAME="airq-data"
ACS_NAME="airq-acs-${SUFFIX}"
ECS_NAME="airq-email-${SUFFIX}"

echo "=== AirQ -> Microsoft Azure (subskrypcja: $SUB_ID) ==="
echo "Grupa: $RG | Aplikacja: $APP_NAME | ACR: $ACR_NAME | Storage: $STG_NAME"
echo ""

echo "1/7 Rejestracja dostawców i rozszerzeń Azure CLI..."
az config set extension.use_dynamic_install=yes_without_prompt -o none
az extension add --name containerapp --upgrade -o none 2>/dev/null || true
az extension add --name communication --upgrade -o none 2>/dev/null || true
for ns in Microsoft.App Microsoft.ContainerRegistry Microsoft.Storage Microsoft.Communication; do
  az provider register --namespace "$ns" -o none 2>/dev/null || true
done

echo "2/7 Grupa zasobów ($RG, region: $PREFERRED_LOC)..."
az group create --name "$RG" --location "$PREFERRED_LOC" -o none

echo "3/7 Trwały magazyn danych (Azure Files pod SQLite /app/data)..."
if ! az storage account show --name "$STG_NAME" --resource-group "$RG" -o none 2>/dev/null; then
  az storage account create \
    --name "$STG_NAME" \
    --resource-group "$RG" \
    --location "$PREFERRED_LOC" \
    --sku Standard_LRS \
    --kind StorageV2 \
    --allow-blob-public-access false \
    -o none
fi
STG_KEY="$(az storage account keys list --resource-group "$RG" --account-name "$STG_NAME" --query '[0].value' -o tsv)"
az storage share-rm create \
  --resource-group "$RG" \
  --storage-account "$STG_NAME" \
  --name "$SHARE_NAME" \
  --quota 5 \
  -o none

echo "4/7 Wysyłka e-maili (Azure Communication Services + AzureManagedDomain)..."
if ! az communication email show --name "$ECS_NAME" --resource-group "$RG" -o none 2>/dev/null; then
  az communication email create \
    --name "$ECS_NAME" \
    --resource-group "$RG" \
    --location "global" \
    --data-location "Europe" \
    -o none
fi

if ! az communication email domain show --resource-group "$RG" --email-service-name "$ECS_NAME" --domain-name "AzureManagedDomain" -o none 2>/dev/null; then
  az communication email domain create \
    --resource-group "$RG" \
    --email-service-name "$ECS_NAME" \
    --domain-name "AzureManagedDomain" \
    --domain-management "AzureManaged" \
    --location "global" \
    -o none
fi

DOMAIN_ID="$(az communication email domain show \
  --resource-group "$RG" \
  --email-service-name "$ECS_NAME" \
  --domain-name "AzureManagedDomain" \
  --query id -o tsv)"
MAIL_DOMAIN="$(az communication email domain show \
  --resource-group "$RG" \
  --email-service-name "$ECS_NAME" \
  --domain-name "AzureManagedDomain" \
  --query mailFromSenderDomain -o tsv)"
ACS_SENDER="DoNotReply@${MAIL_DOMAIN}"

if ! az communication show --name "$ACS_NAME" --resource-group "$RG" -o none 2>/dev/null; then
  az communication create \
    --name "$ACS_NAME" \
    --resource-group "$RG" \
    --location "global" \
    --data-location "Europe" \
    --linked-domains "$DOMAIN_ID" \
    -o none
else
  az communication update \
    --name "$ACS_NAME" \
    --resource-group "$RG" \
    --linked-domains "$DOMAIN_ID" \
    -o none
fi

ACS_CONN="$(az communication list-key --name "$ACS_NAME" --resource-group "$RG" --query primaryConnectionString -o tsv)"
echo "  Nadawca Azure Email: $ACS_SENDER"

echo "5/7 Rejestr obrazów (ACR) i budowanie obrazu w chmurze Azure..."
if ! az acr show --name "$ACR_NAME" --resource-group "$RG" -o none 2>/dev/null; then
  az acr create \
    --resource-group "$RG" \
    --name "$ACR_NAME" \
    --location "$PREFERRED_LOC" \
    --sku Basic \
    --admin-enabled true \
    -o none
fi

ACR_SERVER="$(az acr show --name "$ACR_NAME" --resource-group "$RG" --query loginServer -o tsv)"
ACR_USER="$(az acr credential show --name "$ACR_NAME" --resource-group "$RG" --query username -o tsv)"
ACR_PASS="$(az acr credential show --name "$ACR_NAME" --resource-group "$RG" --query 'passwords[0].value' -o tsv)"

BUILD_ARGS=()
MODELS_BUNDLED="no"
if [ -n "$MODELS_URL" ] && curl -fsIL "${MODELS_URL%/}/daily_ensemble.joblib" >/dev/null 2>&1; then
  echo "  Wykryto modele ML pod MODELS_URL — zostaną wbudowane w chmurze podczas buildu!"
  BUILD_ARGS+=(--build-arg "MODELS_URL=$MODELS_URL")
  MODELS_BUNDLED="yes"
elif [ -f ".azure-models/daily_ensemble.joblib" ]; then
  echo "  Wykryto lokalne modele w .azure-models/ — zostaną wbudowane w obraz."
  MODELS_BUNDLED="yes"
else
  echo "  Uwaga: brak release'u modeli pod $MODELS_URL (aplikacja wstanie z CAMS; modele można dograć później do Azure Files: $SHARE_NAME/models/)."
fi

az acr build \
  --registry "$ACR_NAME" \
  --image "airq:latest" \
  --file Dockerfile.azure \
  "${BUILD_ARGS[@]}" \
  .

echo "6/7 Środowisko Container Apps (--logs-destination none) i podpięcie Azure Files..."
ENV_LOC=""
ENV_NAME=""
# Sprawdź czy środowisko już istnieje w grupie
EXISTING_ENV="$(az containerapp env list --resource-group "$RG" --query '[0].name' -o tsv 2>/dev/null || true)"
if [ -n "$EXISTING_ENV" ]; then
  ENV_NAME="$EXISTING_ENV"
  ENV_LOC="$(az containerapp env show --name "$ENV_NAME" --resource-group "$RG" --query location -o tsv)"
  echo "  Używam istniejącego środowiska: $ENV_NAME ($ENV_LOC)"
else
  for loc in "$PREFERRED_LOC" swedencentral westeurope northeurope germanywestcentral belgiumcentral; do
    cand="airq-env-${loc}"
    echo "  Próbuję region: $loc ..."
    if az containerapp env create \
      --name "$cand" \
      --resource-group "$RG" \
      --location "$loc" \
      --logs-destination none \
      -o none; then
      ENV_NAME="$cand"
      ENV_LOC="$loc"
      echo "  Utworzono środowisko: $ENV_NAME ($ENV_LOC)"
      break
    fi
  done
fi

if [ -z "$ENV_NAME" ]; then
  echo "BŁĄD: nie udało się utworzyć środowiska Container Apps w żadnym regionie." >&2
  exit 1
fi

az containerapp env storage set \
  --name "$ENV_NAME" \
  --resource-group "$RG" \
  --storage-name "airqdata" \
  --storage-type AzureFile \
  --azure-file-account-name "$STG_NAME" \
  --azure-file-account-key "$STG_KEY" \
  --azure-file-share-name "$SHARE_NAME" \
  --access-mode ReadWrite \
  -o none

echo "7/7 Uruchomienie Container App ($APP_NAME) i podpięcie trwałego /app/data..."
IMAGE_REF="${ACR_SERVER}/airq:latest"

# Zachowaj istniejący SECRET_KEY przy re-deployu albo wygeneruj nowy 64-znakowy hex
SECRET_KEY="${SECRET_KEY:-$(openssl rand -hex 32)}"

if ! az containerapp show --name "$APP_NAME" --resource-group "$RG" -o none 2>/dev/null; then
  az containerapp create \
    --name "$APP_NAME" \
    --resource-group "$RG" \
    --environment "$ENV_NAME" \
    --image "$IMAGE_REF" \
    --registry-server "$ACR_SERVER" \
    --registry-username "$ACR_USER" \
    --registry-password "$ACR_PASS" \
    --target-port 8080 \
    --ingress external \
    --cpu 1.0 --memory 2.0Gi \
    --min-replicas 1 --max-replicas 1 \
    --secrets "jwt-secret=$SECRET_KEY" "acs-conn=$ACS_CONN" \
    --env-vars \
      ENV=production \
      SECRET_KEY=secretref:jwt-secret \
      ACS_CONNECTION_STRING=secretref:acs-conn \
      ACS_SENDER="$ACS_SENDER" \
      NOTIFY_SEND_ENABLED=true \
      ADMIN_EMAILS="$ADMIN_EMAILS" \
      RETRAIN_ENABLED=false \
    -o none
else
  az containerapp secret set \
    --name "$APP_NAME" \
    --resource-group "$RG" \
    --secrets "acs-conn=$ACS_CONN" \
    -o none
  az containerapp update \
    --name "$APP_NAME" \
    --resource-group "$RG" \
    --image "$IMAGE_REF" \
    --set-env-vars \
      ENV=production \
      ACS_CONNECTION_STRING=secretref:acs-conn \
      ACS_SENDER="$ACS_SENDER" \
      NOTIFY_SEND_ENABLED=true \
      ADMIN_EMAILS="$ADMIN_EMAILS" \
      RETRAIN_ENABLED=false \
    -o none
fi

FQDN="$(az containerapp show --name "$APP_NAME" --resource-group "$RG" --query properties.configuration.ingress.fqdn -o tsv)"
PUBLIC_HOST="${CUSTOM_DOMAIN:-$FQDN}"
APP_URL="https://${PUBLIC_HOST}"
CORS_LIST="https://${FQDN}"
if [ -n "$CUSTOM_DOMAIN" ] && [ "$CUSTOM_DOMAIN" != "$FQDN" ]; then
  CORS_LIST="${CORS_LIST},https://${CUSTOM_DOMAIN}"
fi

# Ustaw docelowe APP_URL / CORS_ORIGINS oraz zamontuj Azure Files (/app/data z nobrl pod SQLite)
az containerapp update \
  --name "$APP_NAME" \
  --resource-group "$RG" \
  --set-env-vars \
    APP_URL="$APP_URL" \
    CORS_ORIGINS="$CORS_LIST" \
  -o none

TMP_JSON="$(mktemp /tmp/airq-app.XXXXXX.json)"
TMP_YAML="$(mktemp /tmp/airq-app.XXXXXX.yaml)"
trap 'rm -f "$TMP_JSON" "$TMP_YAML"' EXIT

az containerapp show --name "$APP_NAME" --resource-group "$RG" -o json > "$TMP_JSON"
python3 - "$TMP_JSON" "$TMP_YAML" <<'PY'
import json, sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    doc = json.load(f)

tpl = doc.setdefault("properties", {}).setdefault("template", {})
vols = tpl.get("volumes") or []
if not any(v.get("name") == "airq-data-vol" for v in vols):
    vols.append({
        "name": "airq-data-vol",
        "storageName": "airqdata",
        "storageType": "AzureFile",
        "mountOptions": "nobrl,mfsymlinks,cache=none",
    })
tpl["volumes"] = vols

for c in tpl.get("containers") or []:
    mounts = c.get("volumeMounts") or []
    if not any(m.get("mountPath") == "/app/data" for m in mounts):
        mounts.append({"volumeName": "airq-data-vol", "mountPath": "/app/data"})
    c["volumeMounts"] = mounts

with open(sys.argv[2], "w", encoding="utf-8") as f:
    try:
        import yaml
        yaml.safe_dump(doc, f, sort_keys=False)
    except ImportError:
        json.dump(doc, f, indent=2)
PY

az containerapp update --name "$APP_NAME" --resource-group "$RG" --yaml "$TMP_YAML" -o none

VERIFY_ID="$(az containerapp show --name "$APP_NAME" --resource-group "$RG" --query properties.customDomainVerificationId -o tsv)"

echo ""
echo "================================================================"
echo "GOTOWE! AirQ działa na Azure:"
echo "  Adres HTTPS : https://${FQDN}"
echo "  Healthcheck : https://${FQDN}/healthz"
echo "  Nadawca mail: ${ACS_SENDER} (Azure Communication Services)"
echo "  Trwałe dane : Azure Files '${SHARE_NAME}' -> /app/data"
echo "================================================================"

if [ "$MODELS_BUNDLED" != "yes" ]; then
  echo ""
  echo "Modele ML nie były jeszcze dostępne pod MODELS_URL."
  echo "Aby włączyć produkcyjny nowcast +1/+3/+6h i prognozę dobową 1-5 dni:"
  echo "  1) Wgraj daily_ensemble.joblib i hourly_nowcast.joblib na GitHub Release 'models-v1' i uruchom skrypt ponownie,"
  echo "  ALBO 2) w Portalu Azure otwórz Storage Account '$STG_NAME' -> File shares -> '$SHARE_NAME' -> folder 'models'"
  echo "          i wrzuć tam oba pliki .joblib (aplikacja podczyta je od razu bez restartu)."
fi

echo ""
echo "Chcesz podpiąć własną subdomenę (np. airq.tenmc.pl)?"
echo "  1. W panelu DNS dodaj 2 rekordy:"
echo "     TXT   asuid.airq   ->  ${VERIFY_ID}"
echo "     CNAME airq         ->  ${FQDN}   (na Cloudflare: szara chmurka DNS only!)"
echo "  2. Gdy DNS się rozejdzie (dig +short TXT asuid.airq.tenmc.pl), uruchom:"
echo "     D=airq.tenmc.pl"
echo "     az containerapp hostname add -g $RG -n $APP_NAME --hostname \$D && \\"
echo "     az containerapp hostname bind -g $RG -n $APP_NAME --hostname \$D --environment $ENV_NAME --validation-method CNAME && \\"
echo "     az containerapp update -g $RG -n $APP_NAME --set-env-vars APP_URL=https://\$D CORS_ORIGINS=https://\$D -o none && echo Gotowe"
