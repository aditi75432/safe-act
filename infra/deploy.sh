#!/usr/bin/env bash
# Zero-Trust Event-Driven Cloud Run Deployment (3 Least-Privilege SAs + Pub/Sub Push OIDC + min-instances=1).
set -euo pipefail

sed -i 's/\r$//' .env
set -a
source .env
set +a

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID in .env}"
REGION="${GCP_REGION:-asia-south1}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/safe-act-repo/safe-act:latest"

CONTROL_SA="safe-act-control-sa@${PROJECT_ID}.iam.gserviceaccount.com"
AGENT_SA="safe-act-agent-sa@${PROJECT_ID}.iam.gserviceaccount.com"
DASH_SA="safe-act-dashboard-sa@${PROJECT_ID}.iam.gserviceaccount.com"
PUBSUB_SA="safe-act-pubsub-sa@${PROJECT_ID}.iam.gserviceaccount.com"

EXISTING_AGENT_URL=$(gcloud run services describe safe-act-agent --project "$PROJECT_ID" --region "$REGION" --format="value(status.url)" 2>/dev/null || echo "")

echo "==> [1/6] Building container image via Cloud Build: ${IMAGE}"
gcloud builds submit --project "$PROJECT_ID" --tag "$IMAGE" .

echo "==> [2/6] Deploying PRIVATE safe-act-control (ZERO GEMINI_API_KEY, Pub/Sub Reactor, Delegated Policy, min-instances=1)"
gcloud run deploy safe-act-control \
  --project "$PROJECT_ID" \
  --region "$REGION" \
  --image "$IMAGE" \
  --platform managed \
  --service-account "$CONTROL_SA" \
  --no-allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --min-instances 1 \
  --max-instances 3 \
  --timeout 120 \
  --set-env-vars "SAFE_ACT_ENV=gcp,GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},BQ_DATASET=safe_act,PUBSUB_TOPIC=safe-act-live-events,AGENT_URL=${EXISTING_AGENT_URL},DASHBOARD_SA_EMAIL=${DASH_SA},AGENT_SA_EMAIL=${AGENT_SA},CONTROL_SA_EMAIL=${CONTROL_SA},PUBSUB_SA_EMAIL=${PUBSUB_SA},SERVICE_MODULE=safe_act.gateway.control_app:app" \
  --set-secrets "ECA_PRIV_KEY_PEM=eca-ed25519-priv:latest,ECA_PUB_KEY_PEM=eca-ed25519-pub:latest,PAYPAL_CLIENT_ID=paypal-client-id:latest,PAYPAL_CLIENT_SECRET=paypal-secret:latest,SAFE_ACT_STAFF_PASSCODE=safe-act-staff-passcode:latest,SAFE_ACT_ROLE_SIGNING_KEY=safe-act-role-signing-key:latest,SAFE_ACT_CUSTOMER_HMAC_KEY=safe-act-customer-hmac-key:latest"

CONTROL_URL=$(gcloud run services describe safe-act-control --project "$PROJECT_ID" --region "$REGION" --format="value(status.url)")
echo "    Control URL (PRIVATE): ${CONTROL_URL}"

echo "==> [3/6] Deploying PRIVATE safe-act-agent (GEMINI_API_KEY ONLY — Loop A ADK & Loop B ResearchAgent, min-instances=1)"
gcloud run deploy safe-act-agent \
  --project "$PROJECT_ID" \
  --region "$REGION" \
  --image "$IMAGE" \
  --platform managed \
  --service-account "$AGENT_SA" \
  --no-allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --min-instances 1 \
  --max-instances 3 \
  --timeout 180 \
  --set-env-vars "SAFE_ACT_ENV=gcp,GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},CONTROL_URL=${CONTROL_URL},GEMINI_PRIMARY_MODEL=gemini-4-hydrogen,GEMINI_FAST_MODEL=gemini-3.5-flash-lite,MAX_AGENT_STEPS=6,SERVICE_MODULE=safe_act.agents.agent_app:app" \
  --set-secrets "GEMINI_API_KEY=gemini-api-key:latest"

AGENT_URL=$(gcloud run services describe safe-act-agent --project "$PROJECT_ID" --region "$REGION" --format="value(status.url)")
echo "    Agent URL (PRIVATE):   ${AGENT_URL}"

# Ensure control plane has exact CONTROL_URL + AGENT_URL
gcloud run services update safe-act-control \
  --project "$PROJECT_ID" \
  --region "$REGION" \
  --update-env-vars "CONTROL_URL=${CONTROL_URL},AGENT_URL=${AGENT_URL}" --quiet >/dev/null

echo "==> [4/6] Binding strict Cloud Run Invoker IAM (dashboard, agent, control, pubsub)"
gcloud run services remove-iam-policy-binding safe-act-control --project "$PROJECT_ID" --region "$REGION" --member="allUsers" --role="roles/run.invoker" --quiet 2>/dev/null || true
gcloud run services remove-iam-policy-binding safe-act-agent   --project "$PROJECT_ID" --region "$REGION" --member="allUsers" --role="roles/run.invoker" --quiet 2>/dev/null || true

gcloud run services add-iam-policy-binding safe-act-control --project "$PROJECT_ID" --region "$REGION" --member="serviceAccount:${DASH_SA}"   --role="roles/run.invoker" --quiet >/dev/null
gcloud run services add-iam-policy-binding safe-act-control --project "$PROJECT_ID" --region "$REGION" --member="serviceAccount:${AGENT_SA}"  --role="roles/run.invoker" --quiet >/dev/null
gcloud run services add-iam-policy-binding safe-act-control --project "$PROJECT_ID" --region "$REGION" --member="serviceAccount:${PUBSUB_SA}" --role="roles/run.invoker" --quiet >/dev/null
gcloud run services add-iam-policy-binding safe-act-agent   --project "$PROJECT_ID" --region "$REGION" --member="serviceAccount:${DASH_SA}"   --role="roles/run.invoker" --quiet >/dev/null
gcloud run services add-iam-policy-binding safe-act-agent   --project "$PROJECT_ID" --region "$REGION" --member="serviceAccount:${CONTROL_SA}" --role="roles/run.invoker" --quiet >/dev/null

echo "==> [5/6] Deploying PUBLIC safe-act-dashboard (ZERO SECRETS, ZERO BackgroundTasks, min-instances=1)"
gcloud run deploy safe-act-dashboard \
  --project "$PROJECT_ID" \
  --region "$REGION" \
  --image "$IMAGE" \
  --platform managed \
  --service-account "$DASH_SA" \
  --allow-unauthenticated \
  --memory 512Mi \
  --cpu 1 \
  --min-instances 1 \
  --max-instances 3 \
  --timeout 180 \
  --set-env-vars "SAFE_ACT_ENV=gcp,GCP_PROJECT_ID=${PROJECT_ID},GCP_REGION=${REGION},CONTROL_URL=${CONTROL_URL},AGENT_URL=${AGENT_URL},MAX_AGENT_CALLS_PER_HOUR=45,SERVICE_MODULE=safe_act.ui.dashboard_app:app"

DASHBOARD_URL=$(gcloud run services describe safe-act-dashboard --project "$PROJECT_ID" --region "$REGION" --format="value(status.url)")

echo "==> [6/6] Verifying Zero-Trust Isolation Live"
UNAUTH_CTRL=$(curl -s -o /dev/null -w "%{http_code}" "${CONTROL_URL}/health")
UNAUTH_AGENT=$(curl -s -o /dev/null -w "%{http_code}" "${AGENT_URL}/health")
echo "    Unauthenticated direct call to safe-act-control : HTTP ${UNAUTH_CTRL} (expected 403)"
echo "    Unauthenticated direct call to safe-act-agent   : HTTP ${UNAUTH_AGENT} (expected 403)"
echo "    Authenticated status via public dashboard proxy :"
curl -fsS "${DASHBOARD_URL}/api/system-status" && echo ""

echo ""
echo "================================================================"
echo "  SAFE-ACT EVENT-DRIVEN ZERO-TRUST LIVE (${REGION})"
echo "  PUBLIC JUDGE URL : ${DASHBOARD_URL}"
echo "  Control (PRIVATE): ${CONTROL_URL}"
echo "  Agent   (PRIVATE): ${AGENT_URL}"
echo "  Pub/Sub Topic    : safe-act-live-events -> /internal/events/process"
echo "================================================================"
