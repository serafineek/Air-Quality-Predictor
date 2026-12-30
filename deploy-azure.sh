#!/usr/bin/env bash
# Jedno-komendowe wdrożenie AirQ na Microsoft Azure (Azure Cloud Shell / Linux / macOS)
# Działa również na Azure for Students (automatyczny wybór dozwolonych regionów + gotowy obraz z GHCR bez ACR Tasks).
# Stawia: Container App (HTTPS) + oba modele ML + Azure Files (SQLite) + Azure Email (ACS).
#
# Wklej w Azure Cloud Shell (Bash):
#   curl -fsSL https://raw.githubusercontent.com/serafineek/Air-Quality-Predictor/main/deploy-azure.sh | bash
#
# Opcjonalne zmienne:
#   RG="airq-rg"               - nazwa grupy zasobów
#   APP_NAME="airq"            - nazwa Container App
#   LOCATION=""                - konkretny region (puste = automatyczny wybór z dozwolonych regionów subskrypcji)
#   IMAGE_REF=""               - własny obraz Docker (domyślnie ghcr.io/serafineek/air-quality-predictor:latest)
#   ADMIN_EMAILS=""            - e-mail(e) admina (pierwsze konto w pustej bazie i tak dostaje admina automatycznie)
#   CUSTOM_DOMAIN=""           - np. airq.tenmc.pl (jeśli podepniesz własną subdomenę)

set -euo pipefail

ghcr_image_public() {
  local repo="$1" tag="$2"
  python3 - "$repo" "$tag" <<'PY'
import json, sys, urllib.request, urllib.error

repo, tag = sys.argv[1], sys.argv[2]
try:
    tok_url = f"https://ghcr.io/token?scope=repository:{repo}:pull&service=ghcr.io"
    with urllib.request.urlopen(tok_url, timeout=10) as r:
        token = json.loads(r.read().decode()).get("token", "")
    if not token:
        sys.exit(1)
    req = urllib.request.Request(
        f"https://ghcr.io/v2/{repo}/manifests/{tag}",
        method="HEAD",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": (
                "application/vnd.docker.distribution.manifest.v2+json, "
                "application/vnd.oci.image.manifest.v1+json, "
                "application/vnd.oci.image.index.v1+json"
            ),
        },
    )
    with urllib.request.urlopen(req, timeout=10) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
PY
}

main() {
  local REPO_URL="${REPO_URL:-https://github.com/serafineek/Air-Quality-Predictor.git}"
  local REPO_BRANCH="${REPO_BRANCH:-main}"
  local REPO_DIR="${REPO_DIR:-$HOME/Air-Quality-Predictor}"
  local GHCR_REPO="${GHCR_REPO:-serafineek/air-quality-predictor}"
  local GHCR_TAG="${GHCR_TAG:-latest}"
  local RG="${RG:-airq-rg}"
  local APP_NAME="${APP_NAME:-airq}"
  local PREFERRED_LOC="${LOCATION:-}"
  local ADMIN_EMAILS="${ADMIN_EMAILS:-}"
  local CUSTOM_DOMAIN="${CUSTOM_DOMAIN:-}"
  local CUSTOM_IMAGE="${IMAGE_REF:-}"

  if ! az account show -o none 2>/dev/null; then
    echo "BŁĄD: Nie jesteś zalogowany w Azure CLI. Uruchom skrypt w Azure Cloud Shell albo wykonaj najpierw: az login" >&2
    exit 1
  fi

  # Deterministyczny sufiks na bazie ID subskrypcji (unikalne nazwy Storage / ACS, bezpieczny re-deploy)
  local SUB_ID SUFFIX ACR_NAME STG_NAME SHARE_NAME ACS_NAME ECS_NAME
  SUB_ID="$(az account show --query id -o tsv)"
  SUFFIX="$(printf '%s' "$SUB_ID-$RG" | sha256sum | cut -c1-8)"
  ACR_NAME="airqacr${SUFFIX}"
  STG_NAME="airqstg${SUFFIX}"
  SHARE_NAME="airq-data"
  ACS_NAME="airq-acs-${SUFFIX}"
  ECS_NAME="airq-email-${SUFFIX}"

  echo "=== AirQ -> Microsoft Azure (subskrypcja: $SUB_ID) ==="
  echo "Grupa: $RG | Aplikacja: $APP_NAME | Storage: $STG_NAME"
  echo ""

  echo "1/7 Rejestracja dostawców, rozszerzeń i wykrywanie dozwolonych regionów subskrypcji..."
  az config set extension.use_dynamic_install=yes_without_prompt -o none
  az extension add --name containerapp --upgrade -o none 2>/dev/null || true
  az extension add --name communication --upgrade -o none 2>/dev/null || true
  local ns state
  for ns in Microsoft.App Microsoft.Storage Microsoft.Communication; do
    state="$(az provider show --namespace "$ns" --query registrationState -o tsv 2>/dev/null || echo NotRegistered)"
    if [ "$state" != "Registered" ]; then
      echo "  Rejestruję dostawcę $ns (jednorazowo)..."
      az provider register --namespace "$ns" --wait -o none 2>/dev/null || true
    fi
  done

  # Automatyczne wykrycie dozwolonych regionów (kluczowe dla Azure for Students z polityką Allowed Locations)
  local TMP_POLICY TMP_APP_LOCS TMP_EXISTING_LOCS
  TMP_POLICY="$(mktemp /tmp/airq-pol.XXXXXX.json)"
  TMP_APP_LOCS="$(mktemp /tmp/airq-applocs.XXXXXX.json)"
  TMP_EXISTING_LOCS="$(mktemp /tmp/airq-exlocs.XXXXXX.json)"
  az policy assignment list -o json > "$TMP_POLICY" 2>/dev/null || echo "[]" > "$TMP_POLICY"
  az provider show --namespace Microsoft.App --query "resourceTypes[?resourceType=='managedEnvironments'].locations[]" -o json > "$TMP_APP_LOCS" 2>/dev/null || echo "[]" > "$TMP_APP_LOCS"
  az resource list --query "[?type=='Microsoft.App/managedEnvironments'].location" -o json > "$TMP_EXISTING_LOCS" 2>/dev/null || echo "[]" > "$TMP_EXISTING_LOCS"

  local CANDIDATE_REGIONS_STR ACR_REGIONS_STR REGIONS_OUT
  REGIONS_OUT="$(python3 - "$PREFERRED_LOC" "$TMP_POLICY" "$TMP_APP_LOCS" "$TMP_EXISTING_LOCS" <<'PY'
import json, re, sys

pref = (sys.argv[1] or "").strip().lower().replace(" ", "")

def norm(loc: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (loc or "").lower())

def load_json(path):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []

policies = load_json(sys.argv[2])
app_locs_raw = load_json(sys.argv[3])
existing_env_locs = [norm(x) for x in load_json(sys.argv[4]) if x]
app_locs = {norm(x) for x in app_locs_raw if x}

acr_build_locs = {
    "westus", "eastus", "southcentralus", "westeurope", "northeurope", "uksouth", "ukwest",
    "australiaeast", "australiasoutheast", "centralindia", "koreacentral", "francecentral",
    "southafricanorth", "uaenorth", "eastasia", "japaneast", "japanwest", "southeastasia",
    "southindia", "brazilsouth", "canadaeast", "canadacentral", "centralus", "eastus2",
    "northcentralus", "westcentralus", "westus2", "switzerlandnorth", "uaecentral",
    "switzerlandwest", "germanywestcentral", "brazilsoutheast", "norwayeast", "koreasouth",
    "westus3", "norwaywest", "swedencentral", "jioindiawest", "jioindiacentral",
    "australiacentral2", "australiacentral", "qatarcentral", "germanynorth", "polandcentral",
    "francesouth", "italynorth", "israelcentral", "spaincentral", "mexicocentral",
    "taiwannorth", "newzealandnorth",
}

allowed_sets = []
for pol in policies if isinstance(policies, list) else []:
    params = pol.get("parameters") or {}
    if not isinstance(params, dict):
        continue
    for k, v in params.items():
        if "allowedlocation" in k.lower() and isinstance(v, dict) and isinstance(v.get("value"), list):
            vals = {norm(x) for x in v["value"] if isinstance(x, str) and norm(x) != "global"}
            if vals:
                allowed_sets.append(vals)

policy_allowed = set.intersection(*allowed_sets) if allowed_sets else set()
if not policy_allowed and allowed_sets:
    policy_allowed = set.union(*allowed_sets)

eu_order = [
    "polandcentral", "germanywestcentral", "belgiumcentral", "swedencentral",
    "westeurope", "northeurope", "francecentral", "austriaeast", "switzerlandnorth",
    "italynorth", "spaincentral", "norwayeast", "uksouth", "ukwest", "germanynorth",
    "eastus", "eastus2", "westus2", "centralus",
]

def build_list(allowed_filter):
    out = []
    def add(loc):
        if loc and loc not in out:
            out.append(loc)
    if pref and (not allowed_filter or pref in allowed_filter):
        add(pref)
    if policy_allowed:
        both = policy_allowed & allowed_filter if allowed_filter else policy_allowed
        for loc in existing_env_locs:
            if loc in both:
                add(loc)
        for loc in eu_order:
            if loc in both:
                add(loc)
        for loc in sorted(both):
            add(loc)
        if not out:
            for loc in sorted(policy_allowed):
                add(loc)
    else:
        for loc in existing_env_locs:
            if not allowed_filter or loc in allowed_filter:
                add(loc)
        for loc in eu_order:
            if not allowed_filter or loc in allowed_filter:
                add(loc)
    return out

print(" ".join(build_list(app_locs)))
print(" ".join(build_list(acr_build_locs)))
PY
)"
  rm -f "$TMP_POLICY" "$TMP_APP_LOCS" "$TMP_EXISTING_LOCS"

  CANDIDATE_REGIONS_STR="$(printf '%s\n' "$REGIONS_OUT" | sed -n '1p')"
  ACR_REGIONS_STR="$(printf '%s\n' "$REGIONS_OUT" | sed -n '2p')"

  local CANDIDATE_REGIONS=() ACR_REGIONS=()
  # shellcheck disable=SC2206
  CANDIDATE_REGIONS=($CANDIDATE_REGIONS_STR)
  # shellcheck disable=SC2206
  ACR_REGIONS=($ACR_REGIONS_STR)
  if [ "${#CANDIDATE_REGIONS[@]}" -eq 0 ]; then
    CANDIDATE_REGIONS=(belgiumcentral germanywestcentral swedencentral westeurope northeurope polandcentral francecentral eastus)
  fi
  if [ "${#ACR_REGIONS[@]}" -eq 0 ]; then
    ACR_REGIONS=(germanywestcentral swedencentral westeurope northeurope francecentral italynorth spaincentral polandcentral eastus)
  fi
  local DEPLOY_LOC="${CANDIDATE_REGIONS[0]}"
  echo "  Kandydaci regionów (App/Storage): ${CANDIDATE_REGIONS[*]}"
  echo "  Wybrany region główny: $DEPLOY_LOC"

  echo "2/7 Grupa zasobów ($RG)..."
  if ! az group show --name "$RG" -o none 2>/dev/null; then
    local rg_created="no" loc
    for loc in "${CANDIDATE_REGIONS[@]}"; do
      if az group create --name "$RG" --location "$loc" -o none 2>/dev/null; then
        DEPLOY_LOC="$loc"
        rg_created="yes"
        break
      fi
    done
    if [ "$rg_created" != "yes" ]; then
      az group create --name "$RG" --location "$DEPLOY_LOC" -o none
    fi
  else
    echo "  Używam istniejącej grupy zasobów: $RG"
  fi

  echo "3/7 Trwały magazyn danych (Azure Files pod SQLite /app/data)..."
  if ! az storage account show --name "$STG_NAME" --resource-group "$RG" -o none 2>/dev/null; then
    local stg_ok="no" stg_tried="" loc
    for loc in "$DEPLOY_LOC" "${CANDIDATE_REGIONS[@]}"; do
      case " $stg_tried " in *" $loc "*) continue ;; esac
      stg_tried="$stg_tried $loc"
      echo "  Tworzę Storage Account w regionie: $loc ..."
      if az storage account create \
        --name "$STG_NAME" \
        --resource-group "$RG" \
        --location "$loc" \
        --sku Standard_LRS \
        --kind StorageV2 \
        --allow-blob-public-access false \
        -o none; then
        DEPLOY_LOC="$loc"
        stg_ok="yes"
        break
      fi
    done
    if [ "$stg_ok" != "yes" ]; then
      echo "BŁĄD: nie udało się utworzyć Storage Account w żadnym dozwolonym regionie (${CANDIDATE_REGIONS[*]})." >&2
      exit 1
    fi
  else
    DEPLOY_LOC="$(az storage account show --name "$STG_NAME" --resource-group "$RG" --query location -o tsv)"
    echo "  Używam istniejącego Storage Account: $STG_NAME ($DEPLOY_LOC)"
  fi

  local STG_KEY
  STG_KEY="$(az storage account keys list --resource-group "$RG" --account-name "$STG_NAME" --query '[0].value' -o tsv)"
  if ! az storage share-rm show --resource-group "$RG" --storage-account "$STG_NAME" --name "$SHARE_NAME" -o none 2>/dev/null; then
    az storage share-rm create \
      --resource-group "$RG" \
      --storage-account "$STG_NAME" \
      --name "$SHARE_NAME" \
      --quota 5 \
      -o none
  fi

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

  # Ustaw przyjazną nazwę nadawcy "AirQ" zamiast domyślnego "DoNotReply"
  az communication email domain sender-username update \
    --resource-group "$RG" \
    --email-service-name "$ECS_NAME" \
    --domain-name "AzureManagedDomain" \
    --sender-username "donotreply" \
    --display-name "AirQ" \
    -o none 2>/dev/null || true

  local DOMAIN_ID MAIL_DOMAIN ACS_SENDER ACS_CONN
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

  echo "5/7 Obraz aplikacji AirQ (frontend + backend + oba modele ML)..."
  local IMAGE_REF="" REGISTRY_ARGS=()
  if [ -n "$CUSTOM_IMAGE" ]; then
    IMAGE_REF="$CUSTOM_IMAGE"
    echo "  Używam wskazanego obrazu: $IMAGE_REF"
  elif ghcr_image_public "$GHCR_REPO" "$GHCR_TAG"; then
    IMAGE_REF="ghcr.io/${GHCR_REPO}:${GHCR_TAG}"
    echo "  Używam gotowego publicznego obrazu z GitHub Container Registry: $IMAGE_REF"
    echo "  (Nie wymaga płatnego ACR ani ACR Tasks — oszczędza kredyty Azure!)"
    # Posprzątaj ewentualny pusty ACR z poprzedniej próby, żeby nie pobierał opłat
    if az acr show --name "$ACR_NAME" --resource-group "$RG" -o none 2>/dev/null; then
      local acr_repos
      acr_repos="$(az acr repository list --name "$ACR_NAME" -o tsv 2>/dev/null || true)"
      if [ -z "$acr_repos" ]; then
        echo "  Usuwam pusty rejestr ACR ($ACR_NAME), żeby nie naliczał kosztów..."
        az acr delete --name "$ACR_NAME" --resource-group "$RG" --yes -o none 2>/dev/null || true
      fi
    fi
  else
    # Fallback: sprawdź, czy obraz jest już wypchnięty do ACR albo zbuduj przez az acr build (na subskrypcjach z ACR Tasks)
    local has_acr_image="no"
    if az acr show --name "$ACR_NAME" --resource-group "$RG" -o none 2>/dev/null; then
      if az acr repository show-tags --name "$ACR_NAME" --repository airq --query "[?@=='latest']" -o tsv 2>/dev/null | grep -qx "latest"; then
        has_acr_image="yes"
      fi
    fi

    if [ "$has_acr_image" != "yes" ]; then
      local state_acr
      state_acr="$(az provider show --namespace Microsoft.ContainerRegistry --query registrationState -o tsv 2>/dev/null || echo NotRegistered)"
      if [ "$state_acr" != "Registered" ]; then
        az provider register --namespace Microsoft.ContainerRegistry --wait -o none 2>/dev/null || true
      fi

      if az acr show --name "$ACR_NAME" --resource-group "$RG" -o none 2>/dev/null; then
        local existing_acr_loc
        existing_acr_loc="$(az acr show --name "$ACR_NAME" --resource-group "$RG" --query location -o tsv | tr '[:upper:]' '[:lower:]' | tr -d ' ')"
        case " ${ACR_REGIONS[*]} " in
          *" $existing_acr_loc "*) ;;
          *)
            az acr delete --name "$ACR_NAME" --resource-group "$RG" --yes -o none
            sleep 5
            ;;
        esac
      fi

      if ! az acr show --name "$ACR_NAME" --resource-group "$RG" -o none 2>/dev/null; then
        local acr_ok="no" acr_tried="" loc
        for loc in "${ACR_REGIONS[@]}"; do
          case " $acr_tried " in *" $loc "*) continue ;; esac
          acr_tried="$acr_tried $loc"
          if az acr create --resource-group "$RG" --name "$ACR_NAME" --location "$loc" --sku Basic --admin-enabled true -o none; then
            acr_ok="yes"
            break
          fi
        done
        if [ "$acr_ok" != "yes" ]; then
          echo "BŁĄD: nie udało się utworzyć ACR i obraz ghcr.io/${GHCR_REPO}:${GHCR_TAG} nie jest jeszcze publiczny." >&2
          exit 1
        fi
      fi

      if [ ! -f "./Dockerfile.azure" ] || [ ! -f "./backend/bundled_models/SHA256SUMS" ]; then
        echo "  Pobieram repozytorium do lokalnego buildu ACR..."
        if [ -d "$REPO_DIR/.git" ]; then
          git -C "$REPO_DIR" fetch --depth 1 origin "$REPO_BRANCH"
          git -C "$REPO_DIR" checkout -B "$REPO_BRANCH" "origin/$REPO_BRANCH"
        else
          git clone --depth 1 --branch "$REPO_BRANCH" "$REPO_URL" "$REPO_DIR"
        fi
        cd "$REPO_DIR"
      fi

      echo "  Próbuję zbudować obraz przez az acr build..."
      if ! az acr build --registry "$ACR_NAME" --image "airq:latest" --file Dockerfile.azure .; then
        echo "" >&2
        echo "============================================================================" >&2
        echo "Twoja subskrypcja Azure blokuje 'az acr build' (TasksOperationsNotAllowed)." >&2
        echo "Najprostsze obejście (darmowe i bez ACR):" >&2
        echo "  1. Otwórz: https://github.com/users/serafineek/packages/container/air-quality-predictor/settings" >&2
        echo "  2. Kliknij 'Change visibility' -> 'Public' (raz na zawsze)." >&2
        echo "  3. Wklej ponownie tę samą komendę w Azure Cloud Shell." >&2
        echo "============================================================================" >&2
        exit 1
      fi
    fi

    local ACR_SERVER ACR_USER ACR_PASS
    ACR_SERVER="$(az acr show --name "$ACR_NAME" --resource-group "$RG" --query loginServer -o tsv)"
    ACR_USER="$(az acr credential show --name "$ACR_NAME" --resource-group "$RG" --query username -o tsv)"
    ACR_PASS="$(az acr credential show --name "$ACR_NAME" --resource-group "$RG" --query 'passwords[0].value' -o tsv)"
    IMAGE_REF="${ACR_SERVER}/airq:latest"
    REGISTRY_ARGS=(--registry-server "$ACR_SERVER" --registry-username "$ACR_USER" --registry-password "$ACR_PASS")
    echo "  Używam obrazu z ACR: $IMAGE_REF"
  fi

  echo "6/7 Środowisko Container Apps (--logs-destination none) i podpięcie Azure Files..."
  local ENV_LOC="" ENV_NAME="" EXISTING_ENV loc cand
  EXISTING_ENV="$(az containerapp env list --resource-group "$RG" --query '[0].name' -o tsv 2>/dev/null || true)"
  if [ -n "$EXISTING_ENV" ]; then
    ENV_NAME="$EXISTING_ENV"
    ENV_LOC="$(az containerapp env show --name "$ENV_NAME" --resource-group "$RG" --query location -o tsv)"
    echo "  Używam istniejącego środowiska: $ENV_NAME ($ENV_LOC)"
  else
    local tried=""
    for loc in "$DEPLOY_LOC" "${CANDIDATE_REGIONS[@]}"; do
      case " $tried " in *" $loc "*) continue ;; esac
      tried="$tried $loc"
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

  local MOUNT_AZURE_FILES="no"
  if az containerapp env storage set \
    --name "$ENV_NAME" \
    --resource-group "$RG" \
    --storage-name "airqdata" \
    --storage-type AzureFile \
    --azure-file-account-name "$STG_NAME" \
    --azure-file-account-key "$STG_KEY" \
    --azure-file-share-name "$SHARE_NAME" \
    --access-mode ReadWrite \
    -o none 2>/dev/null; then
    MOUNT_AZURE_FILES="yes"
    echo "  Podpięto trwały magazyn Azure Files ($SHARE_NAME)."
  else
    echo "  Środowisko '$ENV_NAME' działa w trybie Express (bez montażu Azure Files) — używam szybkiego lokalnego SQLite w kontenerze (min-replicas=1)."
  fi

  echo "7/7 Uruchomienie Container App ($APP_NAME)..."
  local SECRET_KEY="${SECRET_KEY:-$(openssl rand -hex 32)}"
  local JOURNAL_MODE="WAL"
  if [ "$MOUNT_AZURE_FILES" = "yes" ]; then
    JOURNAL_MODE="DELETE"
  fi

  local ENV_VARS=(
    "ENV=production"
    "SQLITE_JOURNAL_MODE=$JOURNAL_MODE"
    "ACS_CONNECTION_STRING=secretref:acs-conn"
    "ACS_SENDER=$ACS_SENDER"
    "NOTIFY_SEND_ENABLED=true"
    "RETRAIN_ENABLED=false"
  )
  if [ -n "$ADMIN_EMAILS" ]; then
    ENV_VARS+=("ADMIN_EMAILS=$ADMIN_EMAILS")
  fi

  if ! az containerapp show --name "$APP_NAME" --resource-group "$RG" -o none 2>/dev/null; then
    az containerapp create \
      --name "$APP_NAME" \
      --resource-group "$RG" \
      --environment "$ENV_NAME" \
      --image "$IMAGE_REF" \
      ${REGISTRY_ARGS[@]+"${REGISTRY_ARGS[@]}"} \
      --target-port 8080 \
      --ingress external \
      --cpu 1.0 --memory 2.0Gi \
      --min-replicas 1 --max-replicas 1 \
      --secrets "jwt-secret=$SECRET_KEY" "acs-conn=$ACS_CONN" \
      --env-vars "SECRET_KEY=secretref:jwt-secret" "${ENV_VARS[@]}" \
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
      --set-env-vars "${ENV_VARS[@]}" \
      -o none
  fi

  # Zachowaj podpiętą już własną domenę przy ponownym wdrożeniu
  if [ -z "$CUSTOM_DOMAIN" ]; then
    CUSTOM_DOMAIN="$(az containerapp show --name "$APP_NAME" --resource-group "$RG" --query 'properties.configuration.ingress.customDomains[0].name' -o tsv 2>/dev/null || true)"
  fi

  local FQDN PUBLIC_HOST APP_URL CORS_LIST
  FQDN="$(az containerapp show --name "$APP_NAME" --resource-group "$RG" --query properties.configuration.ingress.fqdn -o tsv)"
  PUBLIC_HOST="${CUSTOM_DOMAIN:-$FQDN}"
  APP_URL="https://${PUBLIC_HOST}"
  CORS_LIST="https://${FQDN}"
  if [ -n "$CUSTOM_DOMAIN" ] && [ "$CUSTOM_DOMAIN" != "$FQDN" ]; then
    CORS_LIST="${CORS_LIST},https://${CUSTOM_DOMAIN}"
  fi

  az containerapp update \
    --name "$APP_NAME" \
    --resource-group "$RG" \
    --set-env-vars \
      "APP_URL=$APP_URL" \
      "CORS_ORIGINS=$CORS_LIST" \
    -o none

  if [ "$MOUNT_AZURE_FILES" = "yes" ]; then
    # Podpięcie wolumenu Azure Files (/app/data) z uid/gid=10001 (appuser) i nobrl pod SQLite.
    # Wysyłamy WYŁĄCZNIE properties.template, dzięki czemu sekrety, rejestr i domeny zostają nienaruszone.
    local TMP_JSON TMP_YAML
    TMP_JSON="$(mktemp /tmp/airq-app.XXXXXX.json)"
    TMP_YAML="$(mktemp /tmp/airq-app.XXXXXX.yaml)"
    trap "rm -f '$TMP_JSON' '$TMP_YAML'" EXIT

    az containerapp show --name "$APP_NAME" --resource-group "$RG" -o json > "$TMP_JSON"
    python3 - "$TMP_JSON" "$TMP_YAML" <<'PY'
import json, sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    doc = json.load(f)

tpl = doc.get("properties", {}).get("template", {}) or {}
tpl.pop("revisionSuffix", None)

vol_spec = {
    "name": "airq-data-vol",
    "storageName": "airqdata",
    "storageType": "AzureFile",
    "mountOptions": "nobrl,mfsymlinks,cache=none,uid=10001,gid=10001,dir_mode=0755,file_mode=0644",
}
vols = [v for v in (tpl.get("volumes") or []) if v.get("name") != "airq-data-vol"]
vols.append(vol_spec)
tpl["volumes"] = vols

for c in tpl.get("containers") or []:
    mounts = [m for m in (c.get("volumeMounts") or []) if m.get("mountPath") != "/app/data"]
    mounts.append({"volumeName": "airq-data-vol", "mountPath": "/app/data"})
    c["volumeMounts"] = mounts

patch = {"properties": {"template": tpl}}
with open(sys.argv[2], "w", encoding="utf-8") as f:
    try:
        import yaml
        yaml.safe_dump(patch, f, sort_keys=False)
    except ImportError:
        json.dump(patch, f, indent=2)
PY

    az containerapp update --name "$APP_NAME" --resource-group "$RG" --yaml "$TMP_YAML" -o none
    rm -f "$TMP_JSON" "$TMP_YAML"
  fi

  local VERIFY_ID HEALTH_OK="nie (sprawdź za chwilę)" DATA_INFO i
  VERIFY_ID="$(az containerapp show --name "$APP_NAME" --resource-group "$RG" --query properties.customDomainVerificationId -o tsv 2>/dev/null || true)"
  if [ "$MOUNT_AZURE_FILES" = "yes" ]; then
    DATA_INFO="Azure Files '${SHARE_NAME}' -> /app/data"
  else
    DATA_INFO="Lokalny SQLite w kontenerze (tryb Express, min-replicas=1)"
  fi

  echo "  Czekam na start kontenera (https://${FQDN}/healthz)..."
  for i in $(seq 1 24); do
    if curl -fsS --max-time 5 "https://${FQDN}/healthz" >/dev/null 2>&1; then
      HEALTH_OK="OK (HTTP 200)"
      break
    fi
    sleep 5
  done

  echo ""
  echo "================================================================"
  echo "GOTOWE! AirQ działa na Microsoft Azure:"
  echo "  Adres HTTPS : https://${FQDN}"
  echo "  Healthcheck : ${HEALTH_OK}"
  echo "  Obraz       : ${IMAGE_REF}"
  echo "  Region      : ${ENV_LOC}"
  echo "  Modele ML   : wbudowane (dobowy 1-5 dni + nowcast +1/+3/+6h)"
  echo "  Nadawca mail: ${ACS_SENDER} (Azure Communication Services)"
  echo "  Baza danych : ${DATA_INFO}"
  echo "================================================================"
  echo ""
  echo "Pierwszy krok: wejdź na https://${FQDN}/register i załóż swoje konto"
  echo "(pierwsze konto w bazie automatycznie otrzymuje rolę Administratora)."

  if [ -n "$VERIFY_ID" ] && [ "$MOUNT_AZURE_FILES" = "yes" ]; then
    echo ""
    echo "Opcjonalnie — własna subdomena (np. airq.tenmc.pl):"
    echo "  1. W panelu DNS dodaj 2 rekordy:"
    echo "     TXT   asuid.airq   ->  ${VERIFY_ID}"
    echo "     CNAME airq         ->  ${FQDN}   (na Cloudflare: szara chmurka DNS only!)"
    echo "  2. Gdy DNS się rozejdzie (dig +short TXT asuid.airq.tenmc.pl), uruchom:"
    echo "     D=airq.tenmc.pl"
    echo "     az containerapp hostname add -g $RG -n $APP_NAME --hostname \$D && \\"
    echo "     az containerapp hostname bind -g $RG -n $APP_NAME --hostname \$D --environment $ENV_NAME --validation-method CNAME && \\"
    echo "     az containerapp update -g $RG -n $APP_NAME --set-env-vars APP_URL=https://\$D CORS_ORIGINS=https://${FQDN},https://\$D -o none && echo Gotowe"
  fi
}

main "$@"
