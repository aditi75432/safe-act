#!/usr/bin/env bash
# Build once via Google Cloud Build -> Artifact Registry, then deploy all 3 Safe-Act Cloud Run services.
set -euo pipefail

sed -i 's/\r$//' .env
set -a
source .env
set +a

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID in .env}"
REGION="${GCP_REGION:-asia-south1}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/safe-act-repo/safe-act:latest"

echo "==> [1/5] Building container image via Cloud Build: ${IMAGE}"
gcloud builds submit --project "$PROJECT_ID" --tag "$IMAGE" .

echo "==> [2/5] Deploying safe-act-control (Tier-2 PDP + 14-Check Gateway + PayPal + Firestore + BigQuery)"
gcloud run deploy safe-act-control \
  --project "$PROJECT_ID" \
  --region "$REGION" \
  --image "$IMAGE" \
  --platform managed \
  --allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 3 \
  --timeout 120 \
  --set-env-vars "SAFE_ACT_ENV=gcp,GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},BQ_DATASET=safe_act,SERVICE_MODULE=safe_act.gateway.control_app:app" \
  --set-secrets "ECA_PRIV_KEY_PEM=eca-ed25519-priv:latest,ECA_PUB_KEY_PEM=eca-ed25519-pub:latest,PAYPAL_CLIENT_ID=paypal-client-id:latest,PAYPAL_CLIENT_SECRET=paypal-secret:latest,SAFE_ACT_STAFF_PASSCODE=safe-act-staff-passcode:latest,GEMINI_API_KEY=gemini-api-key:latest"

CONTROL_URL=$(gcloud run services describe safe-act-control --project "$PROJECT_ID" --region "$REGION" --format="value(status.url)")
echo "    Control URL: ${CONTROL_URL}"

echo "==> [3/5] Deploying safe-act-agent (Tier-1 ADK 3-Agent — GEMINI KEY ONLY, ZERO SIGNING/PAYPAL KEYS)"
gcloud run deploy safe-act-agent \
  --project "$PROJECT_ID" \
  --region "$REGION" \
  --image "$IMAGE" \
  --platform managed \
  --allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 3 \
  --timeout 180 \
  --set-env-vars "SAFE_ACT_ENV=gcp,GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},CONTROL_URL=${CONTROL_URL},GEMINI_PRIMARY_MODEL=gemini-4-hydrogen,GEMINI_FAST_MODEL=gemini-3.5-flash-lite,MAX_AGENT_STEPS=6,SERVICE_MODULE=safe_act.agents.agent_app:app" \
  --set-secrets "GEMINI_API_KEY=gemini-api-key:latest"

AGENT_URL=$(gcloud run services describe safe-act-agent --project "$PROJECT_ID" --region "$REGION" --format="value(status.url)")
echo "    Agent URL:   ${AGENT_URL}"

echo "==> [4/5] Deploying safe-act-dashboard (Public Zero-Login Judge Console — ZERO SECRETS)"
gcloud run deploy safe-act-dashboard \
  --project "$PROJECT_ID" \
  --region "$REGION" \
  --image "$IMAGE" \
  --platform managed \
  --allow-unauthenticated \
  --memory 512Mi \
  --cpu 1 \
  --min-instances 0 \
  --max-instances 3 \
  --timeout 180 \
  --set-env-vars "SAFE_ACT_ENV=gcp,GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},CONTROL_URL=${CONTROL_URL},AGENT_URL=${AGENT_URL},MAX_AGENT_CALLS_PER_HOUR=30,SERVICE_MODULE=safe_act.ui.dashboard_app:app"

DASHBOARD_URL=$(gcloud run services describe safe-act-dashboard --project "$PROJECT_ID" --region "$REGION" --format="value(status.url)")

echo "==> [5/5] Verifying live Cloud Run endpoints"
curl -fsS "${CONTROL_URL}/health" && echo ""
curl -fsS "${AGENT_URL}/health" && echo ""
curl -fsS "${DASHBOARD_URL}/health" && echo ""

echo ""
echo "================================================================"
echo "  SAFE-ACT LIVE ON GOOGLE CLOUD RUN (${REGION})"
echo "  PUBLIC JUDGE URL : ${DASHBOARD_URL}"
echo "  Control Plane    : ${CONTROL_URL}"
echo "  Tier-1 ADK Agent : ${AGENT_URL}"
echo "================================================================"
