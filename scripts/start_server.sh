#!/usr/bin/env bash
# start_server.sh — Start the Indic Conformer Triton ASR server.
#
# Usage:
#   bash scripts/start_server.sh           # CPU mode (Mac / no GPU)
#   bash scripts/start_server.sh --gpu     # GPU mode (Linux + NVIDIA)
#   bash scripts/start_server.sh --stop    # Stop running server

set -euo pipefail

IMAGE="paperships/my_images:v2"
CONTAINER_NAME="indic_asr_server"
HTTP_PORT=8000
GRPC_PORT=8001
METRICS_PORT=8002
PLATFORM="linux/amd64"    # image is amd64; on Apple Silicon uses Rosetta

GPU_FLAG=""
while [[ $# -gt 0 ]]; do
  case $1 in
    --gpu)  GPU_FLAG="--gpus all"; shift ;;
    --stop) docker stop "$CONTAINER_NAME" 2>/dev/null && echo "Server stopped."; exit 0 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# Stop any existing instance
docker stop "$CONTAINER_NAME" 2>/dev/null || true
docker rm   "$CONTAINER_NAME" 2>/dev/null || true

echo "🚀  Starting Triton ASR server ($IMAGE) ..."
echo "    HTTP  → http://localhost:${HTTP_PORT}"
echo "    gRPC  → localhost:${GRPC_PORT}"
echo "    Metrics → http://localhost:${METRICS_PORT}/metrics"
echo ""

docker run -d \
  --name "$CONTAINER_NAME" \
  --platform "$PLATFORM" \
  ${GPU_FLAG} \
  -p ${HTTP_PORT}:8000 \
  -p ${GRPC_PORT}:8001 \
  -p ${METRICS_PORT}:8002 \
  "$IMAGE"

echo "⏳  Waiting for server to be ready (up to 120s for large model) ..."
for i in $(seq 1 24); do
  sleep 5
  STATUS=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:${HTTP_PORT}/v2/health/ready 2>/dev/null || echo "000")
  if [[ "$STATUS" == "200" ]]; then
    echo ""
    echo "✅  Server is ready!"
    break
  fi
  echo -n "  [${i}/24] not ready yet (HTTP $STATUS) ..."
  if [[ $i -eq 24 ]]; then
    echo ""
    echo "❌  Server did not become ready in 120s."
    echo "    Check logs: docker logs $CONTAINER_NAME"
    docker logs "$CONTAINER_NAME" 2>&1 | tail -30
    exit 1
  fi
done

echo ""
echo "📋  Loaded models:"
curl -s http://localhost:${HTTP_PORT}/v2/models | python3 -m json.tool 2>/dev/null || \
  curl -s http://localhost:${HTTP_PORT}/v2/models

echo ""
echo "🎙️  Test transcription (requires a WAV file):"
echo "    python inference/triton_client.py --audio examples/sample.wav"
echo ""
echo "🔍  Discover all models:"
echo "    python inference/triton_client.py --audio x.wav --discover"
