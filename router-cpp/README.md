# Zero-GIL `C++20` High-Concurrency Router (`qwen4_router_cpp`)

Zero-dependency modern `C++20` multi-reactor `epoll` HTTP/1.1 router for Qwen4-35B-A3B on 1x/2x/4x NVIDIA DGX Spark clusters, built to eliminate Python's GIL and `read(4096)` SSE coalescing latency at `64`/`128`/`256`+ simultaneous streaming connections.

## Architecture Highlights

- **Multi-Reactor Non-Blocking `epoll`**: 1 accept thread + `W` (`4..8`, configurable via `--workers`) `epoll` worker threads handling both client and upstream sockets non-blockingly with `SO_REUSEADDR`, `listen(..., 1024)`, and `TCP_NODELAY` on every client and upstream socket.
- **Zero-Delay Immediate-Flush SSE Streaming**: Handles upstream `Transfer-Encoding: chunked`, `Content-Length`, and HTTP/1.0 EOF streaming (`serve.server`), emitting HTTP/1.1 `Transfer-Encoding: chunked` with immediate `send(..., MSG_NOSIGNAL)` flush on every upstream slice and backpressure watermarking (`256 KiB` high / `64 KiB` low).
- **Persistent Per-Backend HTTP/1.1 Keep-Alive Pool**: LIFO pool (`--pool-size 256` per backend) with `MSG_PEEK` idle liveness hygiene, automatic 1x transparent retry on stale upstream EOF/reset, and strict mid-SSE disconnect isolation (abruptly closed streams are never returned to the pool and never leak `inflight`).
- **Bit-Exact Routing Parity with `qwen4_router.py`**:
  - RFC 7693 **BLAKE2b-64** consistent-hash KV-prefix affinity (`system` + first `user` turn, multimodal text-only extraction, `/v1/completions` prompt fallback).
  - Hot-reloadable Dreaming Tier 2 prefix pins (`POST /v1/dream/reload`).
  - `>=2` inflight spillover + configurable `--max-per-backend 64` slot cap (`256` streams across 4 nodes balance cleanly `64/64/64/64`).
  - `ollama:` model prefix stripping, `loop_depth`/`best_of_n` stripping, lossless byte-span JSON rewriting (zero DOM re-serialization of tools, schemas, or vision base64 payloads).
  - Transparent Anthropic `/v1/messages` passthrough (`anthropic-version`, `anthropic-beta`, `x-api-key`).
  - Optional `--fallback-py-url` / `--orchestrator-url` delegation for multi-pass `-loop`, `-max`, `-best3`, and `-auto` orchestration while `C++20` owns 100% of hot `d=1` traffic.

## Build & Test

```bash
cd router-cpp
make          # builds qwen4_router_cpp and bench_sse_256 with -O3 -std=c++20 -mcpu=native -Wall -Wextra -Wpedantic (0 warnings)
make test     # runs 6/6 integration & 256-stream barrier tests
```

## Usage

```bash
./qwen4_router_cpp \
  --host 127.0.0.1 --port 8080 \
  --backends http://127.0.0.1:8091 \
  --max-per-backend 64 \
  --pool-size 256 \
  --workers 8
```

With optional Python orchestrator delegation for multi-pass `-loop`/`-max`/`-best3`:

```bash
./qwen4_router_cpp \
  --host 0.0.0.0 --port 8080 \
  --backends http://<NODE_1>:8091,http://<NODE_2>:8091,http://<NODE_3>:8091,http://<NODE_4>:8091 \
  --max-per-backend 64 \
  --fallback-py-url http://127.0.0.1:8085
```

## Verified Benchmarks (DGX Spark ARM64 Grace CPU)

### 1. Live Basalt Compatibility (`tool_audit.py`)
- **`5/5` (100%) PASS**: Multi-turn sequential tools (`lookup_user -> get_order -> issue_refund`), parallel tool calls, forced `tool_choice` + `xgrammar` `json_schema`, streaming SSE `delta.tool_calls`, and Anthropic `/v1/messages` multi-turn `tool_use -> tool_result`.

### 2. 64 / 128 / 256-Stream Synthetic HTTP/SSE Proxy Microbenchmark (4 Epoll Mock Upstreams — Gateway Headroom Only, Not GPU Inference)

**Paced 200 SSE chunks/s per stream (`100` chunks/stream, `5 ms` interval):**

| Streams | Router | Proxy SSE chunks/s | TTFB p50 | TTFB p95 | TTFB p99 | SSE Jitter p99 | CPU Time | CPU % | RSS |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | Python `qwen4_router.py` | 11,565 | 209.4 ms | 231.5 ms | 237.8 ms | 160.1 ms | 0.430 s | 77.7% | 30.0 MiB |
| 64 | **`C++20` `qwen4_router_cpp`** | **11,893** | **33.4 ms** | **40.7 ms** | **40.7 ms** | **5.0 ms** | **0.190 s** | **35.3%** | **3.8 MiB** |
| 128 | Python `qwen4_router.py` | 21,155 | 216.2 ms | 269.2 ms | 281.8 ms | 178.4 ms | 0.830 s | 137.2% | 33.0 MiB |
| 128 | **`C++20` `qwen4_router_cpp`** | **24,549** | **0.75 ms** | **22.1 ms** | **22.1 ms** | **5.0 ms** | **0.310 s** | **59.5%** | **4.0 MiB** |
| 256 | Python `qwen4_router.py` | 32,308 | 277.1 ms | 441.0 ms | 461.7 ms | 177.6 ms | 1.180 s | 148.9% | 37.5 MiB |
| 256 | **`C++20` `qwen4_router_cpp`** | **49,321 (+52.7%)** | **0.95 ms (291x)** | **19.8 ms (22.3x)** | **19.9 ms (23.2x)** | **5.0 ms (35.5x)** | **0.450 s (2.6x)** | **86.7%** | **4.3 MiB (8.7x)** |

**Full-Blast Unpaced Proxy Burst (`128` chunks/stream, `0 ms` interval, `256` streams = `32,768` mock SSE chunks):**
- Python `qwen4_router.py`: `240,770 SSE chunks/s` (`136.1 ms` wall, `58.3 ms` TTFB p50, `128.9 ms` TTFB p99, `0.180 s` CPU, `28.5 MiB` RSS)
- **`C++20` `qwen4_router_cpp`**: **`1,659,346 SSE chunks/s` (`6.89x` faster!)**, `19.7 ms` wall, **`2.29 ms` TTFB p50 (`25.5x` faster!)**, **`16.25 ms` TTFB p99**, **`0.010 s` CPU (`18x` lower!)**, **`4.3 MiB` RSS**

### 3. Real Live Basalt `c=64` Burst A/B (`ABBA` 2-Round Average, `16,384` Generated Tokens/Round)

| Metric | Python `qwen4_router.py` | Zero-GIL `C++20` `qwen4_router_cpp` | Delta |
|---|---:|---:|---:|
| Success | `64/64` (0 errors) | `64/64` (0 errors) | Parity |
| Aggregate Throughput | `920.1 tok/s` | **`935.8 tok/s`** | **`+1.7%`** |
| **TTFT p50** | `4,526.8 ms` | **`3,290.1 ms`** | **`-1,236.7 ms` (`-27.3%`)** |
| **TTFT p95** | `4,728.9 ms` | **`3,384.8 ms`** | **`-1,344.1 ms` (`-28.4%`)** |
| **TTFT p99** | `4,812.3 ms` | **`3,426.2 ms`** | **`-1,386.1 ms` (`-28.8%`)** |
| **Inter-Token SSE Gap p95** | `562.3 ms` | **`278.9 ms`** | **`2.02x` smoother** |
| **Inter-Token SSE Gap p99** | `1,144.3 ms` | **`296.9 ms`** | **`3.85x` lower tail stutter** |
| Router RSS Memory | `29.6 MiB` | **`4.0 MiB`** | **`7.4x` lower RAM** |
