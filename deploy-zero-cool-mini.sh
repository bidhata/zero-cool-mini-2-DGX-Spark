#!/usr/bin/env bash
#
# Zero-Cool-Mini: two DGX Spark, single ConnectX-7 link, HAProxy
#
# Run on Spark 1. Spark 2 is managed over SSH.
#
# Required:
#   SPARK2=192.168.x.y ./deploy-zero-cool-mini.sh deploy
#
# Optional environment:
#   SSH_USER, SPARK2_API_IP, SPARK1_API_IP
#   MODEL_DIR, HF_MODEL, HF_TOKEN (prefer `hf auth login`, not env token)
#   API_PORT=8925, GATEWAY_PORT=9000, CONTEXT_LENGTH=32768
#   MAX_RUNNING_REQUESTS=8, MEM_FRACTION_STATIC=0.75
#   BENCH_CONCURRENCY=8, BENCH_MAX_TOKENS=512
#
# Commands:
#   deploy       preflight, download/verify, deploy replicas, HAProxy, tests
#   status       show containers, API health and gateway health
#   benchmark    run the built-in HTTP benchmark on both replicas
#   rollback     stop/remove containers created by this script
#   tp2-help     print the isolated, experimental TP2/EP2 caveats
#
# This script never changes host networking, Netplan, routes, MTU, RDMA
# configuration, firewall rules, or SSH configuration.
#
set -Eeuo pipefail
IFS=$'\n\t'

VERSION="1.0.0"
ACTION="${1:-deploy}"

# --------------------------- CONFIG ---------------------------

SPARK2="${SPARK2:-}"
SSH_USER="${SSH_USER:-${USER:-ubuntu}}"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=15)

HF_MODEL="${HF_MODEL:-Blackfrost-Research/Zero-Cool-Mini}"
MODEL_DIR="${MODEL_DIR:-/opt/models/Zero-Cool-Mini}"
SGLANG_IMAGE="${SGLANG_IMAGE:-lmsysorg/sglang:inkling-2-mini}"
HAPROXY_IMAGE="${HAPROXY_IMAGE:-haproxy:3.2-alpine}"

API_PORT="${API_PORT:-8925}"
GATEWAY_PORT="${GATEWAY_PORT:-9000}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-32768}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-8}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.75}"
BENCH_CONCURRENCY="${BENCH_CONCURRENCY:-8}"
BENCH_MAX_TOKENS="${BENCH_MAX_TOKENS:-512}"

API_CONTAINER="zero-cool-mini"
HAPROXY_CONTAINER="zero-cool-haproxy"
WORKDIR="${WORKDIR:-$HOME/zero-cool-deployment}"
LOGDIR="$WORKDIR/logs"
REPORTDIR="$WORKDIR/reports"
CONFIGDIR="$WORKDIR/config"
RESULTDIR="$WORKDIR/results"
TIMESTAMP="$(date +%Y%m%d-%H%M%S)"
REPORT="$REPORTDIR/deployment-$TIMESTAMP.txt"

MODEL_SHA="4e633872bc158a4d76b083ce7ec6d105ea9318f337a2be114ef23a61d368191e"
MTP_SHA="7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2"

mkdir -p "$LOGDIR" "$REPORTDIR" "$CONFIGDIR" "$RESULTDIR"

# --------------------------- HELPERS --------------------------

log() { printf '[%s] %s\n' "$(date -Is)" "$*" | tee -a "$REPORT"; }
warn() { printf '[%s] WARNING: %s\n' "$(date -Is)" "$*" | tee -a "$REPORT" >&2; }
die() { warn "$*"; exit 1; }
have() { command -v "$1" >/dev/null 2>&1; }

is_local_spark1() {
    [[ "$SPARK1_HOST" == "localhost" || "$SPARK1_HOST" == "127.0.0.1" ]]
}

# The controller is Spark 1. This script intentionally runs locally there.
SPARK1_HOST="localhost"

remote() {
    local host="$1"; shift
    if [[ "$host" == "localhost" || "$host" == "127.0.0.1" ]]; then
        bash -lc "$*"
    else
        ssh "${SSH_OPTS[@]}" "${SSH_USER}@${host}" "$*"
    fi
}

remote_stdin() {
    local host="$1"; shift
    if [[ "$host" == "localhost" || "$host" == "127.0.0.1" ]]; then
        bash -s
    else
        ssh "${SSH_OPTS[@]}" "${SSH_USER}@${host}" 'bash -s'
    fi
}

need_spark2() {
    [[ -n "$SPARK2" ]] || die "Set SPARK2 to Spark 2's SSH-reachable management IP/name. Example: SPARK2=192.168.1.22 $0 deploy"
}

resolve_ipv4() {
    local host="$1"
    if [[ "$host" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        printf '%s\n' "$host"
    else
        getent ahostsv4 "$host" 2>/dev/null | awk 'NR==1 {print $1}'
    fi
}

# --------------------------- PREFLIGHT ------------------------

preflight_node() {
    local host="$1"
    log "Preflight: $host"
    remote "$host" '
      set -e
      command -v docker >/dev/null
      docker info >/dev/null
      command -v nvidia-smi >/dev/null
      nvidia-smi >/dev/null
      test "$(uname -m)" = aarch64
      test -d /opt || true
    ' || die "Docker/GPU/architecture preflight failed on $host"
    remote "$host" 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader' \
      | tee -a "$REPORT"
    remote "$host" 'docker version --format "{{.Server.Version}}"' \
      | sed "s/^/Docker server version: /" | tee -a "$REPORT"
}

preflight() {
    need_spark2
    have ssh || die "ssh client is required on Spark 1"
    have rsync || die "rsync is required on Spark 1"
    have curl || die "curl is required on Spark 1"
    have sha256sum || die "sha256sum is required on Spark 1"

    log "Zero-Cool-Mini deployment script v$VERSION"
    log "Controller: $(hostname); Spark 2 SSH target: $SPARK2"
    ssh "${SSH_OPTS[@]}" "${SSH_USER}@${SPARK2}" 'hostname' \
      | sed 's/^/Spark 2 hostname: /' | tee -a "$REPORT"

    preflight_node localhost
    preflight_node "$SPARK2"

    if ! have hf; then
        die "Hugging Face CLI (`hf`) is missing on Spark 1. Install huggingface_hub CLI, then run hf auth login."
    fi
    hf auth whoami >/dev/null 2>&1 ||
        die "Spark 1 is not authenticated to Hugging Face. Run: hf auth login"
}

# --------------------------- NETWORK DISCOVERY ----------------

discover_cx7() {
    local host="$1"
    log "Discovering ConnectX/RDMA devices on $host"

    remote "$host" '
      echo "--- ibdev2netdev ---"
      if command -v ibdev2netdev >/dev/null 2>&1; then
        ibdev2netdev
      else
        echo "UNAVAILABLE: ibdev2netdev"
      fi
      echo "--- RDMA devices ---"
      if command -v ibv_devinfo >/dev/null 2>&1; then
        ibv_devinfo -l
      else
        echo "UNAVAILABLE: ibv_devinfo"
      fi
      echo "--- interfaces ---"
      ip -br link
      echo "--- IPv4 addresses ---"
      ip -br -4 addr
      echo "--- routes ---"
      ip route
    ' | tee -a "$REPORT"
}

# Return first netdev mapped to an RDMA device by ibdev2netdev.
discover_first_rdma_pair() {
    local host="$1"
    remote "$host" "if command -v ibdev2netdev >/dev/null 2>&1; then ibdev2netdev 2>/dev/null | awk '/mlx5_/ && /==>/ {print \$1, \$5; exit}'; fi" 2>/dev/null || true
}

discover_network() {
    log "Single-link ConnectX-7 topology discovery (read-only)"
    discover_cx7 localhost
    discover_cx7 "$SPARK2"

    local pair1 pair2
    pair1="$(discover_first_rdma_pair localhost)"
    pair2="$(discover_first_rdma_pair "$SPARK2")"

    CX7_HCA_1="$(awk '{print $1}' <<<"$pair1")"
    CX7_IF_1="$(awk '{print $2}' <<<"$pair1")"
    CX7_HCA_2="$(awk '{print $1}' <<<"$pair2")"
    CX7_IF_2="$(awk '{print $2}' <<<"$pair2")"

    if [[ -z "$CX7_IF_1" || -z "$CX7_IF_2" ]]; then
        warn "Could not automatically map an RDMA device to an interface on both nodes. See topology report; no network changes will be attempted."
        CX7_IF_1="${CX7_IF_1:-unknown}"
        CX7_IF_2="${CX7_IF_2:-unknown}"
    fi

    CX7_IP_1=""
    CX7_IP_2=""
    if [[ "$CX7_IF_1" != unknown ]]; then
        CX7_IP_1="$(ip -o -4 addr show dev "$CX7_IF_1" 2>/dev/null | awk 'NR==1 {split($4,a,"/"); print a[1]}')"
    fi
    if [[ "$CX7_IF_2" != unknown ]]; then
        CX7_IP_2="$(remote "$SPARK2" "ip -o -4 addr show dev '$CX7_IF_2' 2>/dev/null | awk 'NR==1 {split(\\$4,a,\\\"/\\\"); print a[1]}'" 2>/dev/null || true)"
    fi

    {
      echo "Spark1 RDMA HCA: ${CX7_HCA_1:-unknown}"
      echo "Spark1 CX7 interface: ${CX7_IF_1:-unknown}"
      echo "Spark1 CX7 IPv4: ${CX7_IP_1:-none}"
      echo "Spark2 RDMA HCA: ${CX7_HCA_2:-unknown}"
      echo "Spark2 CX7 interface: ${CX7_IF_2:-unknown}"
      echo "Spark2 CX7 IPv4: ${CX7_IP_2:-none}"
    } | tee -a "$REPORT"

    if [[ -n "$CX7_IP_2" ]]; then
        log "Testing Spark1 -> Spark2 ConnectX interface reachability"
        if ping -I "$CX7_IF_1" -c 5 -W 2 "$CX7_IP_2" 2>&1 | tee -a "$REPORT"; then
            log "ConnectX interface ping succeeded"
        else
            warn "ConnectX interface ping failed. This may be ICMP filtering or a path/configuration issue; inspect before distributed inference."
        fi
    else
        warn "No IPv4 address found on Spark 2's discovered ConnectX interface; RDMA test cannot be attempted."
    fi
}

# --------------------------- RDMA VALIDATION ------------------

validate_rdma() {
    log "Non-destructive RDMA validation"

    local ok1=0 ok2=0
    remote localhost 'command -v ibv_devinfo >/dev/null && command -v ib_write_bw >/dev/null' && ok1=1 || true
    remote "$SPARK2" 'command -v ibv_devinfo >/dev/null && command -v ib_write_bw >/dev/null' && ok2=1 || true

    if [[ "$ok1" != 1 || "$ok2" != 1 ||
          -z "${CX7_HCA_1:-}" || -z "${CX7_HCA_2:-}" ||
          -z "${CX7_IP_1:-}" || -z "${CX7_IP_2:-}" ]]; then
        warn "RDMA bandwidth test SKIPPED: ibv_devinfo/ib_write_bw or mapped HCA/IP missing. No packages or network settings were changed."
        return 0
    fi

    remote localhost "ibv_devinfo -d '$CX7_HCA_1' -i 1" \
      >> "$REPORT" 2>&1 || warn "Spark 1 ibv_devinfo reported an issue"
    remote "$SPARK2" "ibv_devinfo -d '$CX7_HCA_2' -i 1" \
      >> "$REPORT" 2>&1 || warn "Spark 2 ibv_devinfo reported an issue"

    # Start a short-lived bandwidth server on Spark 2, then run one client
    # test from Spark 1. No persistent daemon/configuration is created.
    log "Attempting short ib_write_bw test over the discovered single link"
    remote "$SPARK2" \
      "nohup timeout 25s ib_write_bw -d '$CX7_HCA_2' -i 1 --report_gbits > /tmp/zero-cool-ib-write-bw.log 2>&1 </dev/null &"
    sleep 2
    if timeout 20s ib_write_bw -d "$CX7_HCA_1" -i 1 --report_gbits "$CX7_IP_2" \
        2>&1 | tee -a "$REPORT"; then
        log "RDMA bandwidth test completed. Treat this as a transport check, not a sustained application benchmark."
    else
        warn "ib_write_bw did not complete successfully. Inspect HCA selection, RDMA mode, routing and logs; script made no configuration changes."
    fi
    remote "$SPARK2" 'pkill -x ib_write_bw >/dev/null 2>&1 || true' || true
}

validate_nccl() {
    log "NCCL validation capability check"
    local s1 s2
    s1="$(remote localhost 'command -v all_reduce_perf || true')"
    s2="$(remote "$SPARK2" 'command -v all_reduce_perf || true')"

    if [[ -z "$s1" || -z "$s2" ]]; then
        warn "Multi-node NCCL test SKIPPED: nccl-tests all_reduce_perf is not installed on both hosts. This script will not install or compile it implicitly."
        echo "NCCL multi-node: SKIPPED (nccl-tests binary missing)" | tee -a "$REPORT"
        return 0
    fi

    warn "nccl-tests binaries exist, but a correct multi-node run also requires a compatible MPI runtime and SSH/rank setup. This script records availability only; it will not guess an MPI launch command."
    echo "NCCL multi-node: NOT RUN (MPI/runtime compatibility requires explicit validation)" | tee -a "$REPORT"
}

# --------------------------- MODEL ----------------------------

download_and_verify_model() {
    log "Downloading checkpoint on Spark 1: $HF_MODEL"
    sudo mkdir -p "$MODEL_DIR"
    sudo chown "$(id -u):$(id -g)" "$(dirname "$MODEL_DIR")" "$MODEL_DIR" 2>/dev/null || true

    hf download "$HF_MODEL" --local-dir "$MODEL_DIR" \
      2>&1 | tee "$LOGDIR/hf-download-$TIMESTAMP.log"

    verify_model localhost
    log "Preparing model directory on Spark 2"
    remote "$SPARK2" "sudo mkdir -p '$MODEL_DIR' && sudo chown '${SSH_USER}:${SSH_USER}' '$(dirname "$MODEL_DIR")' '$MODEL_DIR'"

    log "Copying checkpoint to Spark 2 (rsync)"
    rsync -a --info=progress2 "$MODEL_DIR/" \
      "${SSH_USER}@${SPARK2}:$MODEL_DIR/" \
      2>&1 | tee "$LOGDIR/rsync-$TIMESTAMP.log"

    verify_model "$SPARK2"
}

verify_model() {
    local host="$1"
    log "Verifying model artifacts on $host"
    remote "$host" "
      set -e
      cd '$MODEL_DIR'
      test -s config.json
      test -s model-00001-of-00001.safetensors
      test -s mtp.safetensors
      echo '$MODEL_SHA  model-00001-of-00001.safetensors' | sha256sum -c -
      echo '$MTP_SHA  mtp.safetensors' | sha256sum -c -
    " | tee -a "$REPORT"
}

# --------------------------- IMAGES ---------------------------

prepare_images() {
    for host in localhost "$SPARK2"; do
        log "Pulling model-specific SGLang image on $host"
        remote "$host" "docker pull '$SGLANG_IMAGE'" \
          2>&1 | tee -a "$REPORT"
        remote "$host" "docker image inspect '$SGLANG_IMAGE' --format 'ID={{.Id}} Architecture={{.Architecture}} OS={{.Os}}'" \
          | tee -a "$REPORT"
    done

    log "Pulling HAProxy image on Spark 1"
    docker pull "$HAPROXY_IMAGE" 2>&1 | tee -a "$REPORT"
}

# --------------------------- INFERENCE ------------------------

deploy_replica() {
    local host="$1"
    log "Deploying independent replica on $host"

    remote "$host" "
      set -e
      docker rm -f '$API_CONTAINER' >/dev/null 2>&1 || true
      docker run -d \
        --name '$API_CONTAINER' \
        --restart unless-stopped \
        --gpus all \
        --network host \
        --ipc host \
        --shm-size 16g \
        --ulimit memlock=-1 \
        --ulimit stack=67108864 \
        -v '$MODEL_DIR:/model:ro' \
        -e SGLANG_DISABLE_CUDNN_CHECK=1 \
        -e SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 \
        -e SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 \
        -e SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 \
        -e SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1 \
        '$SGLANG_IMAGE' \
        python3 -m sglang.launch_server \
        --model-path /model \
        --served-model-name Zero-Cool-Mini \
        --tp 1 --ep 1 \
        --trust-remote-code \
        --attention-backend fa4 \
        --bf16-gemm-backend torch \
        --dtype bfloat16 \
        --page-size 128 \
        --speculative-algorithm DSPARK \
        --speculative-num-draft-tokens 8 \
        --context-length '$CONTEXT_LENGTH' \
        --max-running-requests '$MAX_RUNNING_REQUESTS' \
        --mem-fraction-static '$MEM_FRACTION_STATIC' \
        --grammar-backend xgrammar \
        --enable-multimodal \
        --reasoning-parser inkling \
        --tool-call-parser inkling2 \
        --enable-metrics \
        --host 0.0.0.0 \
        --port '$API_PORT'
    " | tee -a "$REPORT"
}

wait_api() {
    local host="$1"
    log "Waiting for SGLang health endpoint on $host"
    for _ in $(seq 1 180); do
        if remote "$host" "curl -fsS http://127.0.0.1:$API_PORT/health >/dev/null"; then
            remote "$host" "curl -fsS http://127.0.0.1:$API_PORT/v1/models" \
              | tee "$REPORTDIR/$( [[ "$host" == localhost ]] && echo spark1 || echo spark2 )-models-$TIMESTAMP.json"
            log "API healthy on $host"
            return 0
        fi
        sleep 5
    done
    remote "$host" "docker logs --tail 160 '$API_CONTAINER'" \
      | tee "$LOGDIR/$( [[ "$host" == localhost ]] && echo spark1 || echo spark2 )-startup-failure-$TIMESTAMP.log" || true
    die "SGLang did not become healthy on $host"
}

# --------------------------- HAPROXY --------------------------

configure_haproxy() {
    local spark1_api spark2_api
    spark2_api="${SPARK2_API_IP:-$(resolve_ipv4 "$SPARK2")}"
    [[ -n "$spark2_api" ]] || die "Cannot resolve Spark 2 management/API IP. Set SPARK2_API_IP explicitly."

    if [[ -n "${SPARK1_API_IP:-}" ]]; then
        spark1_api="$SPARK1_API_IP"
    else
        spark1_api="$(ip -4 route get "$spark2_api" 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src"){print $(i+1);exit}}')"
    fi
    [[ -n "$spark1_api" ]] || die "Cannot determine Spark 1 management/API IP. Set SPARK1_API_IP explicitly."

    log "HAProxy backends: Spark1=$spark1_api:$API_PORT Spark2=$spark2_api:$API_PORT"

    cat > "$CONFIGDIR/haproxy.cfg" <<EOF
global
    log stdout format raw local0
    maxconn 1024

defaults
    log global
    mode http
    option httplog
    timeout connect 5s
    timeout client 10m
    timeout server 10m
    timeout http-request 30s

frontend zero_cool_api
    bind *:$GATEWAY_PORT
    default_backend zero_cool_workers

backend zero_cool_workers
    balance leastconn
    option httpchk GET /health
    http-check expect status 200
    default-server inter 3s fall 2 rise 2
    server spark1 $spark1_api:$API_PORT check
    server spark2 $spark2_api:$API_PORT check
EOF

    docker rm -f "$HAPROXY_CONTAINER" >/dev/null 2>&1 || true
    docker run -d \
      --name "$HAPROXY_CONTAINER" \
      --restart unless-stopped \
      --network host \
      -v "$CONFIGDIR/haproxy.cfg:/usr/local/etc/haproxy/haproxy.cfg:ro" \
      "$HAPROXY_IMAGE" \
      haproxy -W -db -f /usr/local/etc/haproxy/haproxy.cfg \
      | tee -a "$REPORT"

    sleep 3
    docker ps --filter "name=$HAPROXY_CONTAINER" | tee -a "$REPORT"
    curl -fsS "http://127.0.0.1:$GATEWAY_PORT/health" >/dev/null \
      || die "HAProxy is running but its health endpoint did not return HTTP 200."
    log "HAProxy is responding on port $GATEWAY_PORT"
    log "Gateway URL: http://$spark1_api:$GATEWAY_PORT/v1"
}

# --------------------------- BENCHMARK ------------------------

ensure_bench_client() {
    local path="$RESULTDIR/bench_client.py"
    cat > "$path" <<'PY'
import json, sys, time, threading, urllib.request, statistics

url = sys.argv[1]
conc = max(1, int(sys.argv[2]))
max_tokens = max(8, int(sys.argv[3]))
MODEL = "Zero-Cool-Mini"

PROMPTS = [
    "Solve step by step and double-check your work: What is 137 * 29 + 486? Explain each step.",
    "Solve step by step and double-check your work: What is 241 * 17 + 903? Explain each step.",
    "Solve step by step and double-check your work: What is 89 * 63 + 271? Explain each step.",
    "Solve step by step and double-check your work: What is 312 * 47 + 158? Explain each step.",
    "Solve step by step and double-check your work: What is 57 * 84 + 619? Explain each step.",
    "Solve step by step and double-check your work: What is 426 * 13 + 777? Explain each step.",
    "Solve step by step and double-check your work: What is 193 * 58 + 344? Explain each step.",
    "Solve step by step and double-check your work: What is 268 * 39 + 512? Explain each step.",
]

def one(i, barrier=None):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": PROMPTS[i % len(PROMPTS)]}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    if barrier is not None:
        barrier.wait()
    t0 = time.perf_counter()
    t_first = None
    t_end = t0
    usage = {}
    chunks = 0
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except Exception:
                    continue
                now = time.perf_counter()
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices", []):
                    d = ch.get("delta") or {}
                    text = d.get("content") or d.get("reasoning_content") or ""
                    if text and t_first is None:
                        t_first = now
                    if text:
                        chunks += 1
                    if text or ch.get("finish_reason"):
                        t_end = now
    except Exception as e:
        return {"ok": False, "error": str(e)}
    ct = usage.get("completion_tokens", 0) or chunks
    rt = usage.get("reasoning_tokens", 0)
    ttft = (t_first - t0) if t_first else (t_end - t0)
    decode = max(t_end - (t_first or t0), 1e-6)
    return {"ok": True, "completion_tokens": ct, "reasoning_tokens": rt,
            "latency_s": t_end - t0, "ttft_s": ttft,
            "decode_tps": (ct - 1) / decode if ct > 1 else 0.0,
            "e2e_tps": ct / max(t_end - t0, 1e-6)}

def summarize(label, results, wall=None):
    ok = [r for r in results if r.get("ok")]
    bad = [r for r in results if not r.get("ok")]
    print("\n=== %s ===" % label)
    if not ok:
        print("all requests failed")
        for b in bad:
            print("  error:", b["error"])
        return
    toks = sum(r["completion_tokens"] for r in ok)
    reason = sum(r["reasoning_tokens"] for r in ok)
    print("requests: %d ok, %d failed" % (len(ok), len(bad)))
    print("output tokens: %d total (%d reasoning)" % (toks, reason))
    print("TTFT: avg %.3fs" % statistics.mean(r["ttft_s"] for r in ok))
    print("latency: avg %.2fs" % statistics.mean(r["latency_s"] for r in ok))
    print("decode speed per request: avg %.1f tok/s" % statistics.mean(r["decode_tps"] for r in ok))
    print("e2e speed per request:    avg %.1f tok/s" % statistics.mean(r["e2e_tps"] for r in ok))
    if wall:
        print("AGGREGATE throughput: %.1f tok/s over %.2fs wall" % (toks / wall, wall))

print("target:", url)
print("thinking: server default | temperature=0 | max_tokens=%d" % max_tokens)
print("warming up...")
w = one(0)
print("warmup:", "ok" if w.get("ok") else w.get("error"))

print("\nrunning single stream x3...")
singles = [one(i) for i in range(3)]
summarize("SINGLE REQUEST (c=1)", singles)

print("\nrunning concurrency %d..." % conc)
barrier = threading.Barrier(conc)
results = [None] * conc
threads = []
t_start = time.perf_counter()
for i in range(conc):
    t = threading.Thread(target=lambda i=i: results.__setitem__(i, one(i, barrier)))
    threads.append(t)
    t.start()
for t in threads:
    t.join()
wall = time.perf_counter() - t_start
for i, r in enumerate(results):
    if r and r.get("ok"):
        print("  req %d: %d tok (%d reasoning), decode %.1f tok/s" %
              (i + 1, r["completion_tokens"], r["reasoning_tokens"], r["decode_tps"]))
    else:
        print("  req %d: failed - %s" % (i + 1, r.get("error") if r else "no result"))
summarize("%d CONCURRENT" % conc, results, wall)

if not any(r and r.get("ok") for r in results):
    sys.exit(1)
PY
    printf '%s\n' "$path"
}

benchmark_one() {
    local host="$1"
    local label="$2"
    local output="$RESULTDIR/${label}-benchmark-$TIMESTAMP.txt"
    local url client

    if [[ "$host" == "localhost" || "$host" == "127.0.0.1" ]]; then
        url="http://127.0.0.1:$API_PORT/v1/chat/completions"
    else
        url="http://$(resolve_ipv4 "$host"):$API_PORT/v1/chat/completions"
    fi

    client="$(ensure_bench_client)"
    log "Benchmarking $host via $url (c=1 and c=$BENCH_CONCURRENCY, max_tokens=$BENCH_MAX_TOKENS)"
    if python3 "$client" "$url" "$BENCH_CONCURRENCY" "$BENCH_MAX_TOKENS" | tee "$output"; then
        log "Benchmark completed: $output"
    else
        warn "Benchmark failed: $output"
    fi
}

benchmark_all() {
    benchmark_one localhost spark1
    benchmark_one "$SPARK2" spark2

    log "Gateway smoke test"
    if curl -fsS "http://127.0.0.1:$GATEWAY_PORT/v1/models" \
        | tee "$RESULTDIR/gateway-models-$TIMESTAMP.json"; then
        log "Gateway model endpoint responds"
    else
        warn "Gateway model endpoint failed"
    fi
}

# --------------------------- STATUS / ROLLBACK ----------------

status() {
    need_spark2
    for host in localhost "$SPARK2"; do
        echo "===== $host ====="
        remote "$host" "docker ps -a --filter name='$API_CONTAINER'; curl -sS -o /dev/null -w 'API HTTP %{http_code}\\n' http://127.0.0.1:$API_PORT/health || true"
    done
    echo "===== HAProxy on Spark 1 ====="
    docker ps -a --filter "name=$HAPROXY_CONTAINER"
    curl -sS -o /dev/null -w "Gateway HTTP %{http_code}\n" \
      "http://127.0.0.1:$GATEWAY_PORT/health" || true
}

rollback() {
    need_spark2
    warn "Rollback removes only containers created by this script. Model files, Docker images, host networking and firewall settings are retained."
    read -r -p "Type REMOVE-CONTAINERS to continue: " confirm
    [[ "$confirm" == "REMOVE-CONTAINERS" ]] || die "Rollback cancelled."
    remote localhost "docker rm -f '$API_CONTAINER' >/dev/null 2>&1 || true; docker rm -f '$HAPROXY_CONTAINER' >/dev/null 2>&1 || true"
    remote "$SPARK2" "docker rm -f '$API_CONTAINER' >/dev/null 2>&1 || true"
    log "Containers removed. Model files and images retained."
}

tp2_help() {
    cat <<'EOF'
EXPERIMENTAL TP2/EP2 — NOT RUN BY THIS SCRIPT

The Zero-Cool-Mini model card documents a single-DGX-Spark TP=1/EP=1
serving path and a TP4 B300/GB300 recipe. It does not establish a validated
two-DGX-Spark GB10 TP2/EP2 recipe.

Before attempting TP2/EP2, separately verify:
  1. SGLang's exact distributed launch arguments for this image tag.
  2. GB10/Blackwell kernel support and custom Inkling model code on TP2.
  3. Both nodes use the same image digest and checkpoint hashes.
  4. NCCL multi-node tests pass over the intended ConnectX-7 path.
  5. RDMA transport is active (not silently falling back to sockets).
  6. Failure recovery, rank startup, context, KV cache and MTP correctness.

Do not use the replica HAProxy configuration as a TP2 gateway.
TP2 is one logical model server, not two independent backends.
EOF
}

# --------------------------- MAIN -----------------------------

case "$ACTION" in
    deploy)
        preflight
        discover_network
        validate_rdma
        validate_nccl
        download_and_verify_model
        prepare_images
        deploy_replica localhost
        deploy_replica "$SPARK2"
        wait_api localhost
        wait_api "$SPARK2"
        configure_haproxy
        benchmark_all
        log "Deployment finished. Report: $REPORT"
        log "Review startup logs and benchmark reports before production use."
        ;;
    status)
        status
        ;;
    benchmark)
        need_spark2
        benchmark_all
        ;;
    rollback)
        rollback
        ;;
    tp2-help)
        tp2_help
        ;;
    *)
        echo "Usage: SPARK2=<spark2-management-ip> $0 {deploy|status|benchmark|rollback|tp2-help}"
        exit 2
        ;;
esac
