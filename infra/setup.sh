#!/usr/bin/env bash
# Idempotent Google Cloud bootstrap for Safe-Act (Cloud Run, BigQuery, Firestore, Secret Manager, IAM).
set -euo pipefail

if [[ ! -f ".env" ]]; then
  echo "ERROR: .env not found in $(pwd)" >&2
  exit 1
fi

# Strip Windows CRLF line endings so sourced env vars never carry trailing \r
sed -i 's/\r$//' .env
set -a
source .env
set +a

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID in .env}"
REGION="${GCP_REGION:-asia-south1}"
BUCKET="${PROJECT_ID}-safe-act-data"
PYTHON_BIN="/mnt/d/Downloads-D/pe-aire-live/.venv/bin/python"

echo "==> [1/8] Configuring project=${PROJECT_ID}, region=${REGION}, and ADC quota project"
gcloud config set project "$PROJECT_ID" --quiet
gcloud config set run/region "$REGION" --quiet
gcloud auth application-default set-quota-project "$PROJECT_ID" --quiet

echo "==> [2/8] Enabling required Google Cloud APIs"
gcloud services enable \
  run.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  secretmanager.googleapis.com \
  firestore.googleapis.com \
  bigquery.googleapis.com \
  storage.googleapis.com \
  logging.googleapis.com \
  cloudtrace.googleapis.com

echo "==> [3/8] Provisioning GCS bucket, Artifact Registry, Firestore Native, and BigQuery dataset"
gcloud storage buckets describe "gs://${BUCKET}" >/dev/null 2>&1 || \
  gcloud storage buckets create "gs://${BUCKET}" --location="$REGION" --uniform-bucket-level-access

gcloud artifacts repositories describe safe-act-repo --location="$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create safe-act-repo --repository-format=docker --location="$REGION"

gcloud firestore databases describe --database="(default)" >/dev/null 2>&1 || \
  gcloud firestore databases create --location="$REGION" --type=firestore-native

bq --location="$REGION" show "${PROJECT_ID}:safe_act" >/dev/null 2>&1 || \
  bq --location="$REGION" mk --dataset "${PROJECT_ID}:safe_act"

echo "==> [4/8] Converting 590,540 Vesta CSV rows to Snappy Parquet (fast upload + exact schema)"
TX_PARQUET="/mnt/d/Downloads-D/safe-act-data/train_transaction.parquet"
ID_PARQUET="/mnt/d/Downloads-D/safe-act-data/train_identity.parquet"

"$PYTHON_BIN" - <<PYEOF
import os, duckdb
con = duckdb.connect()
if not os.path.exists("${TX_PARQUET}"):
    con.execute("COPY (SELECT * FROM read_csv_auto('${VESTA_TX_CSV}', sample_size=-1)) TO '${TX_PARQUET}' (FORMAT PARQUET, COMPRESSION SNAPPY)")
if not os.path.exists("${ID_PARQUET}"):
    con.execute("COPY (SELECT * FROM read_csv_auto('${VESTA_ID_CSV}', sample_size=-1)) TO '${ID_PARQUET}' (FORMAT PARQUET, COMPRESSION SNAPPY)")
print("Parquet ready:", os.path.getsize("${TX_PARQUET}") // (1024*1024), "MB +", os.path.getsize("${ID_PARQUET}") // (1024*1024), "MB")
PYEOF

echo "==> [5/8] Uploading Parquet to GCS and loading BigQuery tables"
gcloud storage cp "$TX_PARQUET" "$ID_PARQUET" "gs://${BUCKET}/parquet/"

bq --location="$REGION" load --replace --source_format=PARQUET \
  "${PROJECT_ID}:safe_act.vesta_transactions" "gs://${BUCKET}/parquet/train_transaction.parquet"

bq --location="$REGION" load --replace --source_format=PARQUET \
  "${PROJECT_ID}:safe_act.vesta_identity" "gs://${BUCKET}/parquet/train_identity.parquet"

echo "==> [6/8] Creating least-privilege Zero-Trust Service Accounts"
create_sa() {
  local sa_id="$1"
  local display="$2"
  gcloud iam service-accounts describe "${sa_id}@${PROJECT_ID}.iam.gserviceaccount.com" >/dev/null 2>&1 || \
    gcloud iam service-accounts create "$sa_id" --display-name="$display"
}

if create_sa "sa-agent" "Safe-Act ADK Agent (Zero Keys)" && \
   create_sa "sa-control" "Safe-Act Control Plane (PDP + Gateway)" && \
   create_sa "sa-dashboard" "Safe-Act Public Dashboard (Read-Only)"; then

  for ROLE in roles/bigquery.jobUser roles/bigquery.dataViewer roles/cloudtrace.agent; do
    gcloud projects add-iam-policy-binding "$PROJECT_ID" \
      --member="serviceAccount:sa-agent@${PROJECT_ID}.iam.gserviceaccount.com" \
      --role="$ROLE" --quiet >/dev/null
  done

  for ROLE in roles/datastore.user roles/bigquery.jobUser roles/bigquery.dataViewer roles/cloudtrace.agent; do
    gcloud projects add-iam-policy-binding "$PROJECT_ID" \
      --member="serviceAccount:sa-control@${PROJECT_ID}.iam.gserviceaccount.com" \
      --role="$ROLE" --quiet >/dev/null
  done
  CUSTOM_SA_OK=1
else
  echo "WARN: Lab org policy restricted custom SA creation; will isolate secrets via per-service Cloud Run bindings."
  CUSTOM_SA_OK=0
fi

echo "==> [7/8] Generating Ed25519 keys & storing secrets in Secret Manager"
upsert_secret() {
  local name="$1"
  local file_path="$2"
  if gcloud secrets describe "$name" >/dev/null 2>&1; then
    gcloud secrets versions add "$name" --data-file="$file_path" --quiet >/dev/null
  else
    gcloud secrets create "$name" --data-file="$file_path" --replication-policy="automatic" --quiet >/dev/null
  fi
}

"$PYTHON_BIN" - <<'PYEOF'
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization
priv = Ed25519PrivateKey.generate()
open("/tmp/eca_priv.pem", "wb").write(priv.private_bytes(
    serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
open("/tmp/eca_pub.pem", "wb").write(priv.public_key().public_bytes(
    serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))
PYEOF

upsert_secret "eca-ed25519-priv" "/tmp/eca_priv.pem"
upsert_secret "eca-ed25519-pub"  "/tmp/eca_pub.pem"
rm -f /tmp/eca_priv.pem /tmp/eca_pub.pem

printf "%s" "$GEMINI_API_KEY"       > /tmp/s_gem && upsert_secret "gemini-api-key"   /tmp/s_gem && rm -f /tmp/s_gem
printf "%s" "$PAYPAL_CLIENT_ID"     > /tmp/s_pid && upsert_secret "paypal-client-id" /tmp/s_pid && rm -f /tmp/s_pid
printf "%s" "$PAYPAL_CLIENT_SECRET" > /tmp/s_psc && upsert_secret "paypal-secret"    /tmp/s_psc && rm -f /tmp/s_psc

if [[ "$CUSTOM_SA_OK" == "1" ]]; then
  gcloud secrets add-iam-policy-binding gemini-api-key \
    --member="serviceAccount:sa-agent@${PROJECT_ID}.iam.gserviceaccount.com" \
    --role="roles/secretmanager.secretAccessor" --quiet >/dev/null

  for SEC in eca-ed25519-priv eca-ed25519-pub paypal-client-id paypal-secret; do
    gcloud secrets add-iam-policy-binding "$SEC" \
      --member="serviceAccount:sa-control@${PROJECT_ID}.iam.gserviceaccount.com" \
      --role="roles/secretmanager.secretAccessor" --quiet >/dev/null
  done
fi

echo "==> [8/8] Verifying live BigQuery row counts & Secret Manager inventory"
bq query --use_legacy_sql=false \
  "SELECT (SELECT COUNT(*) FROM \`${PROJECT_ID}.safe_act.vesta_transactions\`) AS tx_rows, (SELECT COUNT(*) FROM \`${PROJECT_ID}.safe_act.vesta_identity\`) AS id_rows"
gcloud secrets list --format="table(name,createTime)"
echo "PHASE 2 COMPLETE."
