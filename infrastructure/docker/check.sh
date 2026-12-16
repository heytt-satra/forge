#!/usr/bin/env bash
# Disposable test. The loopback port and registry vanish with the container.
set -euo pipefail
export FORGE_TOKEN=$(python3 -c 'import secrets; print(secrets.token_hex(24))')
gpu=(--gpus all)
if [[ -c /dev/dxg && -d /usr/lib/wsl/lib ]]; then
  gpu=(--device /dev/dxg -v /usr/lib/wsl:/usr/lib/wsl:ro -e LD_LIBRARY_PATH=/usr/lib/wsl/lib
       -e PATH=/usr/lib/wsl/lib:/usr/local/bin:/usr/bin:/bin)
fi
id=$(docker run --rm -d -p 127.0.0.1::8787 --cap-drop ALL --security-opt no-new-privileges \
  -e FORGE_TOKEN "${gpu[@]}" forge:local)
trap 'docker logs "$id" || true; docker stop "$id" >/dev/null || true' EXIT
export FORGE_URL="http://$(docker port "$id" 8787/tcp | head -1)"
for i in {1..30};do
  if curl -fsS "$FORGE_URL/readyz" >/dev/null 2>&1;then break;fi
  sleep 1
done
curl -fsS "$FORGE_URL/readyz"
FORGE_CHAOS_CONTAINER="$id" python3 tests/lifecycle.py
