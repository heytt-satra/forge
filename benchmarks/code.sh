#!/usr/bin/env bash
# Use only authored runtime, model, API and test source from a pinned revision.
set -euo pipefail
root=${1:-runs/code-512}
mkdir -p "$root"
git ls-tree -r --name-only c07ee5f | grep -E '^(training|runtime|models|cuda|inference|control-plane|tests)/.*\.(cu|cuh|py|go)$' |
  LC_ALL=C sort > "$root/sources"
while read -r f;do
  git show "c07ee5f:$f"
  printf '\n'
done < "$root/sources" > "$root/source"
python3 training/prepare.py "$root/source" "$root" 256
cp models/code.config "$root/config"
FORGE_MB=1024 build/forge train "$root" 512 32 | tee -a "$root/history.jsonl"
for bits in 32 8 4;do
  FORGE_MB=512 FORGE_BITS=$bits build/forge eval "$root"
done
