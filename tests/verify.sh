#!/usr/bin/env bash
set -euo pipefail
mkdir -p runs build
run=$(mktemp -d runs/ci-XXXXXXXX)
make gateway ui primitives
go test -race ./control-plane
python3 tests/operator_test.py
if [[ -n "${KUBEBUILDER_ASSETS:-}" ]]; then python3 tests/kubernetes.py; fi
make prepare RUN="$run"
./build/forge train "$run" | tee "$run/curve.jsonl"
python3 tests/reference.py "$run" --curve "$run/curve.jsonl"
python3 tests/recovery.py
python3 tests/precision.py
python3 tests/tuning.py "$run"
python3 tests/distributed.py
MEMCHECK=1 python3 tests/paged.py "$run"
FORGE_GRAPHS=1 MEMCHECK=1 python3 tests/paged.py "$run"
for bits in 32 8 4; do
  FORGE_BITS=$bits build/forge check-cache "$run"
  FORGE_BITS=$bits build/forge eval "$run"
done
compute-sanitizer --tool memcheck --error-exitcode 9 build/forge dump "$run"
compute-sanitizer --tool memcheck --error-exitcode 9 build/primitives
make bench
if [[ -z "${BASELINE:-}" ]]; then
  echo "Timing recorded without regression comparison. Set BASELINE to a controlled-runner CSV."
fi
