#!/bin/sh
# Serve the app on http://localhost:8765 (WebGPU, module workers and WebCodecs need http, not file://).
# Usage: tools/serve.sh [port]
cd "$(dirname "$0")/.." || exit 1
exec python3 tools/serve.py "${1:-8765}"
