#!/usr/bin/env bash
# Sample REST calls. Assumes the gateway is running at localhost:8000.

set -euo pipefail
BASE="${BASE:-http://localhost:8000}"

echo "==> /generate (auto-routed)"
curl -sS -X POST "$BASE/generate" \
  -H 'content-type: application/json' \
  -d '{"query":"Why is the sky blue?"}' | jq .

echo
echo "==> /generate with forced tier=high"
curl -sS -X POST "$BASE/generate" \
  -H 'content-type: application/json' \
  -d '{"query":"What is 2+2?","override_tier":"high"}' | jq .

echo
echo "==> /chat (multi-turn)"
curl -sS -X POST "$BASE/chat" \
  -H 'content-type: application/json' \
  -d '{
        "messages": [
          {"role":"system","content":"You are a concise assistant."},
          {"role":"user","content":"Summarise the CAP theorem in three bullets."}
        ]
      }' | jq .

echo
echo "==> /health"
curl -sS "$BASE/health" | jq .

echo
echo "==> /metrics (first 20 lines)"
curl -sS "$BASE/metrics" | head -20
