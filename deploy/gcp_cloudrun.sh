#!/usr/bin/env bash
# Deploy NSE LSTM Sentiment API to Google Cloud Run
set -euo pipefail

PROJECT_ID="${GCP_PROJECT_ID:?Set GCP_PROJECT_ID}"
REGION="${GCP_REGION:-asia-south1}"
SERVICE_NAME="nse-lstm-api"
IMAGE="gcr.io/${PROJECT_ID}/${SERVICE_NAME}:latest"

echo "▶ Building and pushing Docker image..."
docker build -f docker/Dockerfile -t "$IMAGE" .
docker push "$IMAGE"

echo "▶ Deploying to Cloud Run..."
gcloud run deploy "$SERVICE_NAME" \
  --image "$IMAGE" \
  --platform managed \
  --region "$REGION" \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2 \
  --concurrency 80 \
  --min-instances 1 \
  --max-instances 10 \
  --set-env-vars "MODEL_DIR=/app/saved_models" \
  --timeout 300

echo "✅ Deployed! Service URL:"
gcloud run services describe "$SERVICE_NAME" --region "$REGION" \
  --format "value(status.url)"
