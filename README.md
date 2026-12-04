# Zero-Cool-Mini on 2× DGX Spark

A production-minded deployment script for serving
[Blackfrost-Research/Zero-Cool-Mini](https://huggingface.co/Blackfrost-Research/Zero-Cool-Mini)
on two NVIDIA DGX Spark systems as **independent SGLang replicas** behind one
HAProxy gateway.

![Bash](https://img.shields.io/badge/Bash-5%2B-4EAA25?logo=gnubash&logoColor=white)
![DGX Spark](https://img.shields.io/badge/Hardware-2%C3%97%20DGX%20Spark-76B900?logo=nvidia&logoColor=white)
![SGLang](https://img.shields.io/badge/Server-SGLang-1f6feb)
![HAProxy](https://img.shields.io/badge/Gateway-HAProxy-326CE5)
![API](https://img.shields.io/badge/API-OpenAI--compatible-412991)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

- One command to download, verify, deploy, health-check, and benchmark
- ~70 tok/s single stream and ~319 tok/s at 8 concurrent through the gateway
- Two TP=1/EP=1 replicas (one per Spark) behind a least-connections gateway
- Verified checkpoint hashes before either replica starts
- 256K-token context support, validated long-range recall
- Built-in HTTP benchmark with no dependency on `sglang.bench_serving`
- Read-only network/RDMA diagnostics: the script never changes host networking

---

## Table of contents

- [Architecture](#architecture)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Step-by-step deployment](#step-by-step-deployment)
- [Commands](#commands)
- [Configuration](#configuration)
- [What `deploy` does](#what-deploy-does)
- [API usage](#api-usage)
- [Thinking / reasoning control](#thinking--reasoning-control)
- [Context length and concurrency](#context-length-and-concurrency)
- [Benchmarks](#benchmarks)
- [Outputs and repo layout](#outputs-and-repo-layout)
- [Operations](#operations)
- [Troubleshooting](#troubleshooting)
- [Security notes](#security-notes)
- [Experimental TP2/EP2](#experimental-tp2ep2)
- [Credits](#credits)
- [Maintainer](#maintainer)
- [License](#license)

---

## Architecture

```
                          clients
                             │
                 http://<spark1>:8888/v1
                             │
                  ┌──────────▼───────────┐
                  │  HAProxy (Spark 1)   │
                  │  leastconn + /health │
                  └──────┬────────┬──────┘
                         │        │
              :8925      │        │      :8925
                  ┌──────▼───┐ ┌──▼───────┐
                  │ Spark 1  │ │ Spark 2  │
                  │  SGLang  │ │  SGLang  │
                  │ TP=1 EP=1│ │ TP=1 EP=1│
                  └──────────┘ └──────────┘
                   Zero-Cool-Mini  Zero-Cool-Mini
```

Each Spark runs the **full model** and serves requests independently. HAProxy
spreads traffic across both replicas and removes a node from rotation when its
`/health` check fails. This is replication, not tensor parallelism: no request
is split across the two machines.

> The model card documents a single-DGX-Spark TP=1/EP=1 path and a TP4
> B300/GB300 recipe. It does not define a validated two-Spark TP2/EP2 recipe.
> This project intentionally deploys two replicas instead. See
> [`tp2-help`](#experimental-tp2ep2).

---

## Requirements

### Hardware

- **2× NVIDIA DGX Spark** (GB10, `aarch64`)
- A ConnectX-7 link is optional for this replica topology: the replicas serve
  independently, and the script only inspects/validates the link
- Enough disk for the checkpoint on each node (about 22 GB for the model, plus
  download/cache headroom)

### Software

| Where | Requirement |
|---|---|
| Both nodes | Docker Engine with NVIDIA Container Toolkit, `nvidia-smi` |
| Both nodes | SGLang image `lmsysorg/sglang:inkling-2-mini` (pulled by the script) |
| Spark 1 (controller) | `bash`, `ssh`, `rsync`, `curl`, `sha256sum`, `python3` |
| Spark 1 (controller) | Hugging Face CLI (`hf`) authenticated with `hf auth login` |
| Spark 1 → Spark 2 | Passwordless SSH (key-based, `BatchMode=yes`) |
| Both nodes | SSH user may run `docker` and `sudo mkdir`/`chown` for the model dir |

### Tested environment

| Component | Version / notes |
|---|---|
| GPU | NVIDIA GB10 (DGX Spark) |
| Docker server | 29.6.2 |
| SGLang image | `lmsysorg/sglang:inkling-2-mini` |
| HAProxy image | `haproxy:3.2-alpine` |
| Model | `Blackfrost-Research/Zero-Cool-Mini` |
| Context | 262,144 tokens (validated) |

---

## Quick start

On **Spark 1**:

```bash
# 1. Get the script
git clone https://github.com/bidhata/zero-cool-mini-2-DGX-Spark zero-cool-mini
cd zero-cool-mini
chmod +x deploy-zero-cool-mini.sh

# 2. Authenticate to Hugging Face once
hf auth login

# 3. Verify Spark 2 is reachable over SSH
ssh root@192.168.1.22 hostname

# 4. Deploy both replicas + gateway
SPARK2=192.168.1.22 GATEWAY_PORT=8888 ./deploy-zero-cool-mini.sh deploy
```

The first startup takes roughly **6–7 minutes per node**: SGLang loads the
weights and captures CUDA graphs before it opens the API port. The script waits
up to 15 minutes per node. If a node is still not healthy after that, it saves
the startup logs and exits.

When it finishes:

```bash
curl http://127.0.0.1:8888/v1/models
curl http://127.0.0.1:8888/health
```

Expected model entry:

```json
{
  "object": "list",
  "data": [
    {
      "id": "Zero-Cool-Mini",
      "object": "model",
      "owned_by": "sglang",
      "root": "Zero-Cool-Mini",
      "max_model_len": 262144
    }
  ]
}
```

> `GATEWAY_PORT` defaults to `9000`. The examples here use `8888`; pick either
> and use it consistently.

For prerequisites, SSH setup, Hugging Face login, verification, and operations,
follow the [step-by-step deployment](#step-by-step-deployment) instead.

---

## Step-by-step deployment

Run these commands on **Spark 1** unless a step says otherwise.

### Step 1 — Verify both nodes

On **each** node:

```bash
uname -m          # must print: aarch64
docker info       # Docker daemon is reachable
nvidia-smi        # GPU is visible
```

DGX Spark systems normally ship with Docker and the NVIDIA Container Toolkit
already configured. Each node also needs roughly **25 GB free** for the
checkpoint, plus additional space for the SGLang and HAProxy container images,
and network access to pull `lmsysorg/sglang:inkling-2-mini` and
`haproxy:3.2-alpine`. If `docker info` or `nvidia-smi` fails, fix the DGX OS /
container toolkit installation before continuing.

### Step 2 — Set up passwordless SSH

The script runs SSH with `BatchMode=yes`, so it cannot answer a password
prompt.

```bash
# Create a key if you do not already have one
test -f ~/.ssh/id_ed25519 || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519

# Copy it to Spark 2
ssh-copy-id root@192.168.1.22

# Verify non-interactive login
ssh -o BatchMode=yes root@192.168.1.22 hostname
```

Replace `192.168.1.22` with Spark 2's real management IP or hostname. If you log
in as a different user, set `SSH_USER` in Step 6 and make sure that user can run
`docker` and `sudo`.

### Step 3 — Install controller tools

```bash
sudo apt-get update
sudo apt-get install -y rsync curl python3 python3-pip
python3 -m pip install -U huggingface_hub
hf --help >/dev/null && echo "hf CLI ready"
```

If `pip` reports an externally-managed environment, install the CLI with
`pipx install huggingface_hub` instead, then reopen the shell. `ssh`,
`sha256sum`, `awk`, `tee`, `ip`, and `ping` are part of the base DGX OS
installation.

### Step 4 — Authenticate to Hugging Face

```bash
hf auth login
hf auth whoami
```

Use an account that can access `Blackfrost-Research/Zero-Cool-Mini`. If the
repository is gated, request access before deploying.

### Step 5 — Get the project

```bash
git clone https://github.com/bidhata/zero-cool-mini-2-DGX-Spark zero-cool-mini
cd zero-cool-mini
chmod +x deploy-zero-cool-mini.sh
```

If you downloaded the ZIP archive instead:

```bash
unzip zero-cool-mini.zip
cd zero-cool-mini
chmod +x deploy-zero-cool-mini.sh
```

### Step 6 — Choose settings

```bash
export SPARK2=192.168.1.22      # Spark 2 SSH address (required)
export SSH_USER=root            # SSH user on Spark 2
export GATEWAY_PORT=8888        # HAProxy port on Spark 1

# Optional overrides
# export CONTEXT_LENGTH=262144
# export MAX_RUNNING_REQUESTS=8
# export MEM_FRACTION_STATIC=0.75
```

See the [Configuration](#configuration) table for every available setting.
`SPARK2` is the only required value.

### Step 7 — Deploy

```bash
./deploy-zero-cool-mini.sh deploy
```

The script will:

1. Preflight both nodes and verify Hugging Face authentication.
2. Discover the ConnectX/RDMA topology and run best-effort RDMA/NCCL checks
   (read-only; missing tools are warnings).
3. Download the checkpoint on Spark 1 and verify its SHA-256 hashes.
4. Copy the checkpoint to Spark 2 with `rsync` and verify it again.
5. Pull the SGLang and HAProxy images.
6. Start one SGLang replica on each node.
7. Wait for both `:8925/health` endpoints.
8. Start HAProxy on `0.0.0.0:$GATEWAY_PORT`.
9. Benchmark both replicas and smoke-test the gateway.

Expect **6–7 minutes per node** for the first startup while SGLang loads
weights and captures CUDA graphs. Follow progress with:

```bash
docker logs -f zero-cool-mini
```

The full report is written to
`$HOME/zero-cool-deployment/reports/deployment-<timestamp>.txt`.

### Step 8 — Verify the gateway

```bash
curl -s http://127.0.0.1:8888/health; echo
curl -s http://127.0.0.1:8888/v1/models | python3 -m json.tool
```

Expected: HTTP 200 from `/health` and a model entry with
`"id": "Zero-Cool-Mini"` and `"max_model_len": 262144` if you enabled 256K
context.

From another machine on the LAN, use Spark 1's address instead of
`127.0.0.1` (for example `http://192.168.1.21:8888/v1`). Make sure the firewall
on Spark 1 allows the gateway port only from trusted networks.

Send a test completion:

```bash
curl -s http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Zero-Cool-Mini",
    "messages": [{"role": "user", "content": "Reply with exactly: OK"}],
    "max_tokens": 32,
    "temperature": 0
  }'
```

### Step 9 — Benchmark

```bash
./deploy-zero-cool-mini.sh benchmark
```

This benchmarks each replica directly (`c=1` and `c=8`) and smoke-tests the
gateway. Results are written to `$HOME/zero-cool-deployment/results/`.

For the cluster-wide `c=8` figure through HAProxy:

```bash
python3 "$HOME/zero-cool-deployment/results/bench_client.py" \
  http://127.0.0.1:8888/v1/chat/completions 8 512
```

### Step 10 — Optional: enable 256K context

```bash
CONTEXT_LENGTH=262144 MAX_RUNNING_REQUESTS=8 ./deploy-zero-cool-mini.sh deploy
```

This restarts both replicas. See
[Context length and concurrency](#context-length-and-concurrency) for the
memory trade-offs.

### Step 11 — Operate and roll back

```bash
# Health and container status
./deploy-zero-cool-mini.sh status

# Logs
docker logs -f zero-cool-mini
docker logs -f zero-cool-haproxy

# Remove only the containers (model files and images are kept)
./deploy-zero-cool-mini.sh rollback
```

---

## Commands

```bash
SPARK2=<spark2-ip> ./deploy-zero-cool-mini.sh <command>
```

| Command | Description |
|---|---|
| `deploy` | Preflight, discover network, validate RDMA/NCCL, download + verify model, pull images, start both replicas, configure HAProxy, run benchmarks |
| `status` | Show containers, per-node API health, and gateway health |
| `benchmark` | Benchmark each node directly (`c=1` and `c=N`) and smoke-test the gateway |
| `rollback` | Remove containers created by this script (model files and images are kept) |
| `tp2-help` | Print the experimental TP2/EP2 caveats; no TP2 deployment is performed |

Examples:

```bash
# Full deployment
SPARK2=192.168.1.22 GATEWAY_PORT=8888 ./deploy-zero-cool-mini.sh deploy

# 256K context
SPARK2=192.168.1.22 GATEWAY_PORT=8888 \
  CONTEXT_LENGTH=262144 ./deploy-zero-cool-mini.sh deploy

# Quick health check
SPARK2=192.168.1.22 GATEWAY_PORT=8888 ./deploy-zero-cool-mini.sh status

# Benchmark both replicas
SPARK2=192.168.1.22 GATEWAY_PORT=8888 \
  BENCH_CONCURRENCY=8 BENCH_MAX_TOKENS=512 \
  ./deploy-zero-cool-mini.sh benchmark

# Rollback (prompts for confirmation)
SPARK2=192.168.1.22 ./deploy-zero-cool-mini.sh rollback
```

`rollback` asks you to type `REMOVE-CONTAINERS`. It removes only the SGLang and
HAProxy containers; model files, Docker images, and host settings stay intact.

---

## Configuration

All settings are environment variables.

| Variable | Default | Purpose |
|---|---|---|
| `SPARK2` | *(required)* | Spark 2's SSH-reachable management IP or hostname |
| `SSH_USER` | current user (`root` in tested setup) | SSH user for Spark 2 |
| `SPARK2_API_IP` | resolved from `SPARK2` | IP HAProxy uses to reach Spark 2's API |
| `SPARK1_API_IP` | auto-detected via `ip route get` | IP HAProxy uses to reach Spark 1's API |
| `HF_MODEL` | `Blackfrost-Research/Zero-Cool-Mini` | Hugging Face model repo |
| `MODEL_DIR` | `/opt/models/Zero-Cool-Mini` | Checkpoint location on both nodes |
| `SGLANG_IMAGE` | `lmsysorg/sglang:inkling-2-mini` | Inference image |
| `HAPROXY_IMAGE` | `haproxy:3.2-alpine` | Gateway image |
| `API_PORT` | `8925` | SGLang OpenAI API port on each node |
| `GATEWAY_PORT` | `9000` | Public HAProxy port on Spark 1 |
| `CONTEXT_LENGTH` | `32768` | SGLang `--context-length` |
| `MAX_RUNNING_REQUESTS` | `8` | SGLang `--max-running-requests` |
| `MEM_FRACTION_STATIC` | `0.75` | Fraction of GPU memory reserved for the engine |
| `BENCH_CONCURRENCY` | `8` | Concurrency for the built-in benchmark |
| `BENCH_MAX_TOKENS` | `512` | Output cap for benchmark requests |
| `WORKDIR` | `$HOME/zero-cool-deployment` | Logs, reports, config, and benchmark results |

> `SPARK2` is the **management/SSH** address. HAProxy's backend address is
> resolved separately (`SPARK2_API_IP`), so an SSH alias or a private management
> IP works even when the inference traffic uses a different interface.

Runtime directories:

```
$WORKDIR/
├── config/haproxy.cfg
├── logs/
├── reports/
└── results/
```

---

## What `deploy` does

1. **Preflight** both nodes: Docker, GPU visibility, `aarch64`, SSH, and the
   required controller tools. Confirms Hugging Face authentication.
2. **Discovers** ConnectX/RDMA devices, interfaces, addresses, and routes
   (read-only). Pings the discovered peer interface if an IP is available.
3. **Validates RDMA/NCCL on a best-effort basis.** If `ib_write_bw` or
   `nccl-tests` is missing, it records a warning and continues. Nothing is
   installed and no network configuration is changed.
4. **Downloads** the checkpoint on Spark 1 with `hf download`, then verifies:

   ```
   sha256(model-00001-of-00001.safetensors)
   sha256(mtp.safetensors)
   ```

5. **Copies** the verified checkpoint to Spark 2 with `rsync` and verifies the
   hashes again on the remote node.
6. **Pulls** the SGLang image on both nodes and the HAProxy image on Spark 1.
7. **Starts one replica per node** with `--restart unless-stopped`,
   `--gpus all`, `--network host`, `--ipc host`, a read-only model mount, and
   the model-specific SGLang flags (FA4 attention, DSPARK speculative decoding,
   xgrammar, Inkling reasoning/tool parsers, multimodal enabled).
8. **Waits** for `/health` on both `:8925` endpoints.
9. **Writes and starts HAProxy** on `0.0.0.0:<GATEWAY_PORT>` with least-conn
   balancing and active `/health` checks against both replicas.
10. **Benchmarks** each replica and smoke-tests the gateway.

The report for each run is written to:

```
$WORKDIR/reports/deployment-<timestamp>.txt
```

---

## API usage

The gateway exposes the standard OpenAI-compatible endpoints:

| Endpoint | Description |
|---|---|
| `GET /health` | HAProxy / backend health |
| `GET /v1/models` | Served model metadata |
| `POST /v1/chat/completions` | Chat completions (streaming supported) |

### Basic request

```bash
curl -s http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Zero-Cool-Mini",
    "messages": [
      {"role": "user", "content": "Explain why the sky is blue in two sentences."}
    ],
    "max_tokens": 512,
    "temperature": 0
  }'
```

### Higher thinking effort

```bash
curl -s http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Zero-Cool-Mini",
    "messages": [
      {"role": "user", "content": "Find the smallest n such that n! has exactly 2026 trailing zeros."}
    ],
    "max_tokens": 4096,
    "temperature": 0,
    "chat_template_kwargs": {"reasoning_effort": "max"}
  }'
```

### Streaming

```bash
curl -N http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Zero-Cool-Mini",
    "messages": [{"role": "user", "content": "Write a short poem about GPUs."}],
    "max_tokens": 256,
    "stream": true,
    "stream_options": {"include_usage": true}
  }'
```

---

## Thinking / reasoning control

Thinking is **on by default**. The model's chat template applies
`reasoning_effort = 0.9` ("high") when no value is supplied. Control it with
`chat_template_kwargs.reasoning_effort`:

| Value | Numeric | Notes |
|---|---|---|
| `none` | `0.0` | Lowest reasoning; not a hard off switch |
| `minimal` | `0.1` | |
| `low` | `0.2` | |
| `medium` | `0.7` | |
| `high` | `0.9` | **Default** |
| `xhigh` | `0.99` | Same ceiling as `max` |
| `max` | `0.99` | Highest available effort |

The template rejects values above `0.99`. At `max`, give the model a larger
output budget: `max_tokens` of **4096–8192** is a good starting point for hard
problems, otherwise the response may exhaust its budget mid-reasoning.

Verified on a hard trailing-zeros problem:

| Effort | Reasoning tokens | Result | Time |
|---|---|---|---|
| default `high` | 751 | Correct | 20.1 s |
| `max`, `max_tokens=2048` | 2048 | Cut off | 32.9 s |
| `max`, `max_tokens=4096` | 2691 | Correct | 52.8 s |

---

## Context length and concurrency

The model supports **262,144 tokens**. The script defaults to **32,768** for a
simple, conservative deployment. Set `CONTEXT_LENGTH` to raise it:

```bash
SPARK2=192.168.1.22 GATEWAY_PORT=8888 \
  CONTEXT_LENGTH=262144 MAX_RUNNING_REQUESTS=8 \
  ./deploy-zero-cool-mini.sh deploy
```

Each DGX Spark has roughly **1.03M tokens of shared KV-cache capacity** across
concurrent requests. Context length and full-window concurrency trade off:

| Context | Concurrent slots | Practical behavior |
|---|---|---|
| 32K | 8 | Plenty of headroom; simplest default |
| 128K | 8 | Eight 128K requests fit the KV pool |
| 256K | 8 | Up to ~4 full-window requests resident per node; extras queue or preempt |
| 256K | 4 | Guarantees four full-window requests per node |

Long-context validation on this deployment:

| Check | Result |
|---|---|
| 50,445-token prompt | Accepted |
| Cold run | 17.8 s |
| Cached repeat | 1.6 s |
| Long-range recall | Correct (`73` from the start of the prompt) |

Changing context or concurrency restarts both replicas, which means another
~6–7 minute startup.

---

## Benchmarks

### Test setup

All figures below were measured on **2026-12-05** on two DGX Spark (GB10)
nodes with:

- `CONTEXT_LENGTH=262144`, `MAX_RUNNING_REQUESTS=8`
- one replica per node, each `TP=1`, `EP=1`
- thinking at the model default (`high`, 0.9)
- `temperature=0`, `max_tokens=512`, streaming enabled
- 3 single-stream runs and 8 parallel requests per target

### Through HAProxy (both nodes, port 8888)

| Metric | `c=1` | `c=8` |
|---|---:|---:|
| Decode speed per request | **69.7 tok/s** | **46.5 tok/s** |
| End-to-end per request | 66.1 tok/s | 44.3 tok/s |
| Time to first token (avg) | 0.350 s | 0.517 s |
| Average latency | 6.61 s | 10.52 s |
| **Aggregate throughput** | ~70 tok/s | **319.1 tok/s** |

At `c=8`, HAProxy splits the requests about four per node, so 319.1 tok/s is
cluster-wide. Per-request decode is higher than the per-node `c=8` case because
each node only runs four streams.

### Per replica (direct `:8925`)

| Metric | Spark 1 `c=1` | Spark 2 `c=1` | Spark 1 `c=8` | Spark 2 `c=8` |
|---|---:|---:|---:|---:|
| Decode speed per request | **68.0 tok/s** | **68.1 tok/s** | 38.5 tok/s | 37.8 tok/s |
| End-to-end per request | 65.8 tok/s | 65.8 tok/s | 37.5 tok/s | 36.9 tok/s |
| Time to first token (avg) | 0.229 s | 0.232 s | 0.313 s | 0.314 s |
| Average latency | 6.63 s | 6.63 s | 12.14 s | 12.53 s |
| **Aggregate throughput** | 68.0 tok/s | 68.1 tok/s | **243.8 tok/s** | **258.5 tok/s** |

The `c=8` direct-endpoint rows are a single-node saturation test: all eight
streams hit the same replica. Production traffic through HAProxy avoids that
by spreading requests across both nodes.

### Notes

- Decode speed excludes prefill time; end-to-end speed includes it.
- Per target, the three single-stream runs produced 1,306 output tokens total
  (724 reasoning). The gateway `c=8` run produced 3,713 tokens (1,709 reasoning).
- The two nodes are within roughly 6% of each other on every metric.
- Expect some run-to-run variance; thinking effort, prompt length, and
  concurrency all change these numbers.

Reproduce the per-replica numbers with:

```bash
SPARK2=192.168.1.22 GATEWAY_PORT=8888 \
  BENCH_CONCURRENCY=8 BENCH_MAX_TOKENS=512 \
  ./deploy-zero-cool-mini.sh benchmark
```

For the cluster-wide `c=8` aggregate, point the generated client at the gateway:

```bash
python3 "$HOME/zero-cool-deployment/results/bench_client.py" \
  http://127.0.0.1:8888/v1/chat/completions 8 512
```

The built-in benchmark is a self-contained streaming HTTP client. The
`lmsysorg/sglang:inkling-2-mini` image does not ship `sglang.bench_serving`, so
the script writes `$WORKDIR/results/bench_client.py` and measures TTFT, latency,
decode throughput, and aggregate throughput directly.

Per-run results:

```
$WORKDIR/results/
├── bench_client.py
├── spark1-benchmark-<timestamp>.txt
├── spark2-benchmark-<timestamp>.txt
└── gateway-models-<timestamp>.json
```

---

## Outputs and repo layout

```
.
├── deploy-zero-cool-mini.sh
├── LICENSE
└── README.md
```

Runtime artifacts are kept outside the repository under
`$HOME/zero-cool-deployment/`:

```
zero-cool-deployment/
├── config/haproxy.cfg
├── logs/
│   ├── hf-download-<timestamp>.log
│   ├── rsync-<timestamp>.log
│   └── spark{1,2}-startup-failure-<timestamp>.log   # only on failure
├── reports/
│   └── deployment-<timestamp>.txt
└── results/
    ├── bench_client.py
    ├── spark{1,2}-benchmark-<timestamp>.txt
    └── gateway-models-<timestamp>.json
```

The script is safe to re-run: it removes and recreates the containers, resumes
the Hugging Face download, re-copies the checkpoint, re-verifies hashes, and
rewrites the HAProxy configuration.

---

## Operations

### Logs

```bash
# Startup and inference logs for a replica
docker logs -f zero-cool-mini

# Gateway logs (backend selection, health checks)
docker logs -f zero-cool-haproxy
```

### Health

```bash
# Per node
curl http://127.0.0.1:8925/health
curl http://192.168.1.22:8925/health

# Gateway
curl http://127.0.0.1:8888/health
curl http://127.0.0.1:8888/v1/models
```

### Container behavior

| Setting | Value |
|---|---|
| API container | `zero-cool-mini` |
| Gateway container | `zero-cool-haproxy` |
| Restart policy | `unless-stopped` |
| Network mode | host |
| Model mount | read-only |
| GPU access | all GPUs |
| Shared memory | 16 GB |
| `memlock` ulimit | unlimited |

### Ports

| Port | Where | Purpose |
|---|---|---|
| `8925/tcp` | both nodes | SGLang OpenAI API |
| `8888/tcp` (configurable) | Spark 1 | HAProxy gateway |
| `9000/tcp` | Spark 1 | Gateway default if `GATEWAY_PORT` is unset |

---

## Troubleshooting

| Symptom | What to check |
|---|---|
| `SGLang did not become healthy on <host>` | Inspect `docker logs --tail 200 zero-cool-mini` and `$WORKDIR/logs/spark*-startup-failure-*.log`. First startup legitimately takes 6–7 minutes. |
| `:8925` not listening during startup | Expected while weights load and CUDA graphs are captured. The script waits up to 15 minutes. |
| No `zero-cool-haproxy` container | The deploy stopped before the gateway step. Read the end of `$WORKDIR/reports/deployment-*.txt`. |
| Gateway returns 502/503 | One or both backends are unhealthy. Check each node's `:8925/health` and HAProxy logs. |
| `hf auth whoami` fails | Run `hf auth login` on Spark 1. |
| SSH preflight fails | Confirm `ssh <user>@$SPARK2 hostname` works without a password prompt and that `SSH_USER` is correct. |
| RDMA/NCCL warnings | These are non-fatal capability checks. The replicas do not require multi-node NCCL. |
| Port already in use | Pick different `API_PORT` / `GATEWAY_PORT`, or stop the conflicting service. |
| GPU out of memory | Lower `MEM_FRACTION_STATIC` (for example `0.70`) or reduce `CONTEXT_LENGTH`. |
| Benchmark fails | Make sure the target endpoint is healthy first. Benchmark failures are warnings and do not fail the deploy. |

Useful diagnostics:

```bash
docker ps -a
docker inspect zero-cool-mini
docker inspect zero-cool-haproxy
ss -ltnp | grep -E ':(8925|8888|9000)\b'
nvidia-smi
```

---

## Security notes

- **The API has no authentication.** HAProxy binds to all interfaces on
  `GATEWAY_PORT`. Restrict access with a firewall, VPN, or an authenticated
  reverse proxy before exposing it beyond a trusted network.
- The SGLang launch uses `--trust-remote-code`, which executes Python code from
  the model repository. Only use a checkpoint you trust, and keep the pinned
  SHA-256 values in the script up to date with the model revision you intend to
  serve.
- The model is mounted read-only into the containers.
- The script does not alter host networking, Netplan, routes, MTU, RDMA
  configuration, firewall rules, or SSH configuration. Network discovery and
  RDMA tests are read-only and best-effort.
- `rollback` removes only the containers created by this script.

---

## Experimental TP2/EP2

The script does **not** deploy TP2/EP2. Two independent replicas behind HAProxy
are not the same as one tensor-parallel server.

To print the caveats:

```bash
./deploy-zero-cool-mini.sh tp2-help
```

Before attempting TP2/EP2, separately verify SGLang's distributed launch
arguments, GB10/Blackwell kernel support, matching image and checkpoint hashes,
multi-node NCCL over ConnectX-7, active RDMA transport, and failure recovery.

---

## Credits

- Model: [Blackfrost-Research/Zero-Cool-Mini](https://huggingface.co/Blackfrost-Research/Zero-Cool-Mini)
- Inference server: [SGLang](https://github.com/sgl-project/sglang)
- Load balancer: [HAProxy](https://www.haproxy.org/)

The model and container images are governed by their own licenses and terms.
This project is not affiliated with NVIDIA, Blackfrost Research, or the SGLang
project.

---

## Maintainer

**Krish Paul** · [@bidhata](https://github.com/bidhata) · [me@krishnendu.com](mailto:me@krishnendu.com)

Issues, suggestions, and pull requests are welcome.

---

## License

This project is licensed under the [MIT License](LICENSE).

Copyright (c) 2026 Krish Paul.

The Zero-Cool-Mini model, SGLang, and HAProxy remain under their respective
licenses.
