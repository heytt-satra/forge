# syntax=docker/dockerfile:1
FROM node:22.16.0-bookworm-slim AS console
WORKDIR /src
COPY dashboard/package*.json ./
RUN npm ci
COPY dashboard/ ./
RUN npm run build

FROM golang:1.24.6-bookworm AS gateway
WORKDIR /src
COPY go.mod ./
COPY control-plane ./control-plane
RUN go test ./control-plane && CGO_ENABLED=0 go build -trimpath -o /gateway ./control-plane

FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS engine
ARG ARCH=89
WORKDIR /src
COPY Makefile ./
COPY cuda ./cuda
COPY runtime ./runtime
COPY distributed ./distributed
COPY models ./models
COPY training ./training
COPY inference ./inference
RUN make ARCH=$ARCH build/forge

FROM ubuntu:24.04 AS base
RUN apt-get update && apt-get install -y --no-install-recommends python3 ca-certificates libstdc++6 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility FORGE_ADDR=0.0.0.0:8787 PYTHONDONTWRITEBYTECODE=1
COPY training/*.py training/corpus.txt ./training/
COPY models/*.config ./models/
COPY infrastructure/operator/*.py ./infrastructure/operator/
RUN mkdir -p runs && chown 10001:10001 runs
EXPOSE 8787
USER 10001:10001
HEALTHCHECK --interval=20s --timeout=4s CMD ["python3","-c","import urllib.request;urllib.request.urlopen('http://127.0.0.1:8787/healthz',timeout=2)"]
CMD ["build/gateway"]

FROM base AS local
COPY --chmod=755 build/forge build/gateway ./build/
COPY dashboard/dist ./dashboard/dist

FROM base AS release
COPY --from=engine /src/build/forge ./build/forge
COPY --from=gateway /gateway ./build/gateway
COPY --from=console /src/dist ./dashboard/dist
