# HTTP interface

The gateway serves HTTP on loopback port 8787. When FORGE_TOKEN is set, send `Authorization: Bearer <token>` to the API and metrics paths. An external bind requires at least 24 characters. The root page contains no training data. A configured token can be entered in the dashboard and is held in session storage.

| Method | Path | Behavior |
|---|---|---|
| GET | /healthz | Process liveness |
| GET | /readyz | GPU discovery readiness |
| GET | /api/status | Job history, GPU readings, release, rollout status and recent latency |
| POST | /api/jobs?preset=tiny&priority=3 | Queue raw UTF-8 text. Preset can be tiny or code. Priority is 0 to 9, higher first |
| DELETE | /api/jobs/{id} | Cancel a queued or running trainer |
| POST | /api/deploy/{id}?bits=8 | Evaluate and switch to an eligible model |
| POST | /api/canary/{id}?bits=8 | Begin 20% canary for non-streaming alias requests |
| DELETE | /api/canary | Discard a pending rollout |
| POST | /api/rollback | Re-evaluate and restore the previous release |
| POST | /api/models/{id}?bits=8 | Evaluate a ready run and keep it warm under its ID |
| DELETE | /api/models/{id} | Drain and unload a secondary decoder |
| GET | /v1/models | List stable and secondary versions |
| POST | /v1/chat/completions | Chat completion subset with optional SSE |
| GET | /metrics | Prometheus exposition |

## Example session

```sh
base=http://127.0.0.1:8787
curl -fsS --data-binary @training/corpus.txt "$base/api/jobs?preset=tiny&priority=3"
curl -fsS "$base/api/status"
# Replace RUN_ID with a ready ID returned above.
curl -fsS -X POST "$base/api/deploy/RUN_ID?bits=8"
curl -fsSN "$base/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"forge","messages":[{"role":"user","content":"int "}],"stream":true,"max_tokens":8}'
```

A request accepts the forge alias or a loaded version ID, text messages, stream, max_tokens from 1 to 32, top_k from 1 to 64 an integer seed and optional priority from 0 to 9. The gateway joins message contents with line breaks. It does not implement role-specific instruction semantics, multimodal messages, tool calls or every OpenAI parameter. Greedy top-1 is the default. This tokenizer has no special end-of-sequence marker. Generation ends at the requested length. SSE emits a role, content deltas, a length finish reason and [DONE]. Partial UTF-8 characters are joined across tokens.

## Limits and operational behavior

The tiny preset trains 200 steps at context 32 and reserves 64 MiB per worker. The code preset trains 512 steps at context 256 with a 1 GiB training arena and a 512 MiB serving arena. Each model owns eight context budgets of eight-token pages. Completed prompt pages can be shared while tails remain exclusive. Inputs must yield more than one context of tokens in each split. Raw limits are 512 bytes for tiny, 8 KiB for code and 4 MiB maximum. A highly repetitive file can fail post-BPE validation even when it passes the byte limit.

There is one training child and one stable serving child, with up to two additional pinned models and one temporary canary. Jobs are recoverable on this host. The scheduler rechecks free VRAM, reserves headroom, accepts 16 queued training jobs and accepts up to 16 concurrent generation requests, eight per GPU batch. There is no multi-tenant isolation. The operator is a separate Kubernetes execution path. The gateway does not submit Kubernetes Jobs.

An invalid payload returns 400, a full queue 429, an unavailable model 404 or 503 and a rejected deployment 422. A disconnect drops just its sequence at the next decode boundary. A dead decoder is reloaded on the next request. A failed candidate is discarded. After a process restart, only the committed release pointer is loaded.


## Model residency

Each secondary must pass the same quality, latency, memory and admission checks. It gets its own tokenizer, GPU arena, KV pages and batch scheduler. The global 16-request limit still applies. Set the chat model to its exact ID to bypass canary sampling. Unloading removes the ID from new requests before draining in-flight work. Promotion removes a redundant resident copy. Restart discards secondary selections and restores the stable release. Batch and cache gauges report the most recent worker update. Request counters are global.
