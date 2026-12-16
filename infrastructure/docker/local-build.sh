#!/usr/bin/env bash
# Use prebuilt Linux binaries on legacy Docker daemons without BuildKit.
set -euo pipefail
sed -n '/^FROM ubuntu:24.04 AS base/,/^FROM base AS release/{ /^FROM base AS release/d; p; }' infrastructure/docker/Dockerfile |
  sed 's/COPY --chmod=755/COPY/' > build/Localfile
tar cf - build/Localfile build/gateway build/forge dashboard/dist models/*.config training/*.py training/corpus.txt infrastructure/operator/*.py |
  docker build -t forge:local -f build/Localfile -
