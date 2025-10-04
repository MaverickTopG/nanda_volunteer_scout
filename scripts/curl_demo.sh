#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
REPO_ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
PAYLOAD_FILE="$SCRIPT_DIR/demo_payload.json"
ENDPOINT=${1:-"http://127.0.0.1:8080/v1/chat"}

if [[ ! -f "$PAYLOAD_FILE" ]]; then
  echo "Payload file not found at $PAYLOAD_FILE" >&2
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required to run this script." >&2
  exit 1
fi

printf 'Posting %s to %s\n\n' "$PAYLOAD_FILE" "$ENDPOINT"

curl -i \
  -X POST "$ENDPOINT" \
  -H "Content-Type: application/json" \
  --data-binary @"$PAYLOAD_FILE"

printf '\n'
