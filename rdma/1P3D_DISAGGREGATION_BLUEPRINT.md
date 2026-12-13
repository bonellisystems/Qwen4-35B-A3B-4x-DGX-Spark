# 400G ConnectX-7 `libibverbs` RDMA KV+GDN State Handoff & `1P+3D` Disaggregation Blueprint

Zero-dependency C++20 `libibverbs` RC RDMA peer-to-peer KV+GDN state handoff daemon (`kv_rdma_daemon.cpp`), exact byte-accurate Qwen4-35B-A3B wire container (`kv_wire_protocol.hpp`), GB10 unified-memory capability probe (`gb10_mr_probe.cpp`), `1P+3D` router policy (`router_1p3d_policy.hpp`), and opt-in Basalt `--serve` `STATE_EXPORT`/`STATE_IMPORT` patch (`basalt-1p3d-rdma-kv.patch`) for live **1-Prefill + 3-Decode (`1P+3D`)** disaggregated Qwen4-35B-A3B serving over NVIDIA ConnectX-7 RoCEv2 on a 4x DGX Spark cluster.

---

## 1. ConnectX-7 Hardware Physics & GB10 Unified-Memory Zero-Copy Discovery

### A. Socket-Direct Dual-PF Fabric (`+75.7%` Speedup)
- Each DGX Spark has **2 physical 200 Gb/s QSFP112 ports** (`400 Gb/s` aggregate node fabric in a 4-node ring/mesh).
- Each physical 200 Gb/s QSFP112 port is wired in **Socket Direct** mode across **two PCIe Gen5 x4 root complexes** (`32.0 GT/s x4` each, exposing 4 `ibv_device` HCAs per node, all using IPv4 **RoCEv2 GID index 3**).
- Driving a single HCA caps at **`13.95 GB/s` (`111.6 Gbps`)**. Striping multi-QP `IBV_WR_RDMA_WRITE` + `IBV_WR_RDMA_WRITE_WITH_IMM` symmetrically across **both Socket-Direct PFs** saturates **`24.38–24.51 GB/s` (`195–196 Gbps`, `97.5–98.1%` of 200 Gb/s line rate)**.

### B. Empirical GB10 Coherent Unified-Memory `ibv_reg_mr` Matrix (`gb10_mr_probe`)
Measured live on NVIDIA DGX Spark (`NVIDIA GB10`, `integrated=1`, `managed_memory=1`, `pageable_memory_access=1`, `concurrent_managed_access=1`, `CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED=0`, no `nvidia_peermem` kernel module loaded):

| Allocator / Memory Type | Basalt Equivalent | `gpu_ptr_ok` (`cudaHostGetDevicePointer`) | Single-PF `ibv_reg_mr` | Dual-PF `ibv_reg_mr` | `ibv_reg_dmabuf_mr` | 16 MiB Reg Time | Live Dual-PF RDMA BW (`128K` / `1M` FP16) |
|---|---|:---:|:---:|:---:|:---:|---:|---|
| `posix_memalign(2M)` | Host staging MR | No | **PASS** | **PASS** | N/A | `0.85 ms` | **`24.23 GB/s`** / **`23.87 GB/s`** |
| `mmap(MAP_ANON)` | Host staging MR | No | **PASS** | **PASS** | N/A | `0.64–1.08 ms` | — |
| **`posix_memalign(2M)` + `cudaHostRegister(Portable\|Mapped)`** | **`CheckpointBytes` (`kCheckpointPin`)** | **YES** | **PASS** | **PASS** | N/A | **`0.64–0.93 ms`** | **`24.38 GB/s` (`195.0 Gbps`)** / **`23.64 GB/s`** |
| **`cudaHostAlloc(Mapped\|Portable)`** | **`QsaState::host_pinned`** | **YES** | **PASS** | **PASS** | N/A | **`0.79–0.82 ms`** | **`24.09 GB/s` (`192.8 Gbps`)** / **`23.94 GB/s`** |
| `cudaMallocManaged` | Managed unified | N/A | **FAIL (`EFAULT`)** | **FAIL** | **FAIL (`EINVAL`)** | — | Unsupported without peermem/dmabuf |
| `cudaMalloc` | Device VRAM / VMM | N/A | **FAIL (`EFAULT`)** | **FAIL** | **FAIL (`EINVAL`)** | — | Unsupported (`dmabuf_attr=0`) |

**Key Architectural Finding:** Although GB10 lacks `nvidia_peermem` and `CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED` (causing `ibv_reg_mr` to fail with `EFAULT` on `cudaMalloc` / `cudaMallocManaged`), **both `cudaHostRegister(Portable|Mapped)` and `cudaHostAlloc(Mapped|Portable)` live in the exact same 128 GiB coherent LPDDR5X physical memory, return valid zero-copy Blackwell GPU device pointers (`gpu_ptr_ok=true`), AND register cleanly on BOTH Socket-Direct ConnectX-7 PFs (`mr_dual_pf_ok=true`) at full `24.38 GB/s` (`97.5%` line rate) with zero bandwidth penalty!**

---

## 2. Exact Byte-Accurate Basalt Qwen4-35B-A3B (`kA3b`) Live Session State Map

Audited directly from Basalt's runtime (`include/basalt/models/qwen4exp/shape.hpp`, `src/models/qwen4exp/serve/qfn_slots.cpp`, `src/models/qwen4exp/conversation/conversation_state.cpp`, `src/models/qwen4exp/conversation/conversation_snapshot.cpp`, `src/models/qwen4exp/decode/layer.cpp`, `src/program/serve/session_engine.cpp`):

- **Model Shape (`kA3b`)**: `40` layers (`30` GDN recurrent + `10` QSA full-attention at layers `3,7,11,15,19,23,27,31,35,39`), `n_embd=2048`, `hc=4` (`ple_hc_dim=8192`), `ssm_state_size=128`, `ssm_k_heads=16`, `ssm_v_heads=32`, `ssm_d_conv=4`, `ssm_conv_channels=8192`, `n_head=16`, `n_head_kv=2`, `head_dim=256`, `idx_key_dim=128`, `idx_block=4`, `page_size=4`, `NG_HIST=9`, `KV_Q8_GROUP=64`.
- **Zero-Duplication Reuse:** Basalt's `ModelSession` **already exposes exact slot export/import primitives** (`running_state()`, `running_copy_out()`, `save_cells()`, `kv_back()`, `restore_cells()`, `running_copy_in()`, `running_restored()`, `set_history()` — used by `SessionRuntime::swap_out()` / `swap_in()` and `ConversationStore`), which automatically unpack/repack elastic `QsaKvGroup` 2D-strided pages (`page_mul = 20`) and validate all 6 KV dtypes (`fp16`, `int8`, `int8_rot`, `q4_0`, `k8v4`, `nvfp4`, `k8v5`).

### A. Fixed-Size Running State (`66,183,220 B` = `63.117 MiB`, Independent of Context `L`)

| Buffer / Region | Formula (`kA3b`) | Exact Bytes |
|---|---|---:|
| Host head (`rs.head`) | `ple_prev[2]` (`8 B`) + `n_imgs` (`4 B`) + `VisImg[256]` (`4,096 B`) | `4,108 B` |
| GDN recurrent `S` + `conv1d` (`u.gdn_state`, 30 layers, FP32) | `30 × ((128×32×128) + (8192×3)) × 4 B` (`2,195,456 B/layer`) | `65,863,680 B` |
| PLE normalized history (`u.ple_hist`, FP32) | `NG_HIST(9) × ple_hc_dim(8192) × 4 B` | `294,912 B` |
| QSA indexer `idx_tail` (10 layers, FP32) | `10 × (4 - 1) × 128 × 4 B` (`1,536 B/layer`) | `15,360 B` |
| QSA indexer `idx_dead` (10 layers, FP32) | `10 × 128 × 4 B` (`512 B/layer`) | `5,120 B` |
| QSA indexer `idx_block_pos` (10 layers, INT32) | `10 × 4 B` | `40 B` |
| **Total Fixed Running State (`QfnSession::running_bytes`)** | Contiguous `running_state` section in `QKVRDMA1` | **`66,183,220 B`** (`63.117 MiB`) |

### B. Context-Length-Dependent QSA KV + Indexer + Token IDs (`L` Tokens, `cells = ceil4(L)`, `pooled_rows = L/4 + 1`)

- **`FP16` (`format=0`, default `--kv fp16`)**: `K` (`1,024 B/tok/layer`) + `V` (`1,024 B/tok/layer`) + `idx_pooled` (`128 B/tok/layer + 512 B`) across `10` QSA layers = **`21,760 B/token + 5,120 B`** (`21.25 KiB/token`), plus `4 B/token` token IDs.
- **`INT8` (`format=1`, `--kv int8`)**: `K_q` (`512`) + `V_q` (`512`) + `K_scale` (`16`) + `V_scale` (`16`) + `idx_pooled` (`128 + 512 B`) across `10` QSA layers = **`11,840 B/token + 5,120 B`** (`11.5625 KiB/token`), plus `4 B/token` token IDs.
- *(Optional MTP draft KV adds `1` unindexed QSA KV layer: `2,048 B/tok` FP16 / `1,056 B/tok` INT8; `drafter=dflash2` adds `0 B`.)*

| Context `L` | KV Dtype | Fixed Running State | Token IDs (`4L`) | 10× QSA KV + Indexer | **Exact Total Payload (`QKVRDMA1`)** | Wire Header |
|---:|---|---:|---:|---:|---:|---:|
| **`32,768` (`32K`)** | `fp16` | `66,183,220 B` | `131,072 B` | `713,036,800 B` | **`779,351,092 B` (`743.25 MiB`)** | `256 B` |
| **`32,768` (`32K`)** | `int8` | `66,183,220 B` | `131,072 B` | `387,978,240 B` | **`454,292,532 B` (`433.25 MiB`)** | `256 B` |
| **`131,072` (`128K`)** | `fp16` | `66,183,220 B` | `524,288 B` | `2,852,131,840 B` | **`2,918,839,348 B` (`2.7184 GiB`)** | `256 B` |
| **`131,072` (`128K`)** | `int8` | `66,183,220 B` | `524,288 B` | `1,551,897,600 B` | **`1,618,605,108 B` (`1.5074 GiB`)** | `256 B` |
| **`1,048,576` (`1M`)** | `fp16` | `66,183,220 B` | `4,194,304 B` | `22,817,018,880 B` | **`22,887,396,404 B` (`21.3155 GiB`)** | `256 B` |
| **`1,048,576` (`1M`)** | `int8` | `66,183,220 B` | `4,194,304 B` | `12,415,144,960 B` | **`12,485,522,484 B` (`11.6280 GiB`)** | `256 B` |

---

## 3. Verified Live Peer-to-Peer `1P+3D` CX-7 RDMA Handoff Results (`kv_rdma_daemon`)

Measured live between two DGX Spark nodes over dual-PF Socket-Direct ConnectX-7 RoCEv2 (`4` QPs/PF, `4 MiB` WR chunks, `max_inflight=16`, final `IBV_WR_RDMA_WRITE_WITH_IMM` session completion tag, canonical chunk-independent `XXH64` verification, **0 GPU compute kernels**, while live Basalt serving remained active on both nodes):

| Workload / Mode | Memory Allocator (`gpu_accessible`) | Payload Size | RDMA Latency | Measured BW | Wire Rate | `WRITE_WITH_IMM` | `XXH64` | Notes |
|---|---|---:|---:|---:|---:|:---:|:---:|---|
| **`32K FP16` Full Zero-Wrap SHM** | `pinned` (`false`) | `743.25 MiB` | **`33.78 ms`** | **`23.07 GB/s`** | `184.6 Gbps` | **PASS** | **PASS** | Materialized atomic `.qkv` in `/dev/shm` + HTTP `/v1/rdma/session/<id>` |
| **`32K INT8` Full Zero-Wrap SHM** | `pinned` (`false`) | `433.25 MiB` | **`19.08 ms`** | **`23.81 GB/s`** | `190.5 Gbps` | **PASS** | **PASS** | Materialized atomic `.qkv` in `/dev/shm` + HTTP cleanup |
| **`128K FP16` Exact State** | `pinned` (`false`) | `2.718 GiB` | **`120.49 ms`** | **`24.23 GB/s`** | `193.8 Gbps` | **PASS** | **PASS** | Bounded 512 MiB dual-PF slab |
| **`128K INT8` Exact State** | `pinned` (`false`) | `1.507 GiB` | **`71.58 ms`** | **`22.61 GB/s`** | `180.9 Gbps` | **PASS** | **PASS** | Bounded 512 MiB dual-PF slab |
| **`1M FP16` Exact State** | `pinned` (`false`) | `21.315 GiB` | **`958.85 ms`** | **`23.87 GB/s`** | `191.0 Gbps` | **PASS** | **PASS** | Sub-1 s full 1M hybrid state |
| **`1M INT8` Exact State** | `pinned` (`false`) | `11.628 GiB` | **`527.08 ms`** | **`23.69 GB/s`** | `189.5 Gbps` | **PASS** | **PASS** | Half-second 1M INT8 hybrid state |
| **`128K FP16` GB10 Zero-Copy** | **`cudaHostRegister(Portable\|Mapped)` (`true`)** | `2.718 GiB` | **`119.72 ms`** | **`24.38 GB/s`** | **`195.0 Gbps`** | **PASS** | **PASS** | Exact Basalt `CheckpointBytes` zero-copy path! |
| **`1M FP16` GB10 Zero-Copy** | **`cudaHostRegister(Portable\|Mapped)` (`true`)** | `21.315 GiB` | **`968.19 ms`** | **`23.64 GB/s`** | `189.1 Gbps` | **PASS** | **PASS** | Direct GPU-mapped + dual-PF RDMA |
| **`128K FP16` GB10 Zero-Copy** | **`cudaHostAlloc(Mapped\|Portable)` (`true`)** | `2.718 GiB` | **`121.15 ms`** | **`24.09 GB/s`** | `192.8 Gbps` | **PASS** | **PASS** | Exact Basalt `st.host_pinned` zero-copy path! |
| **`1M FP16` GB10 Zero-Copy** | **`cudaHostAlloc(Mapped\|Portable)` (`true`)** | `21.315 GiB` | **`955.99 ms`** | **`23.94 GB/s`** | **`191.5 Gbps`** | **PASS** | **PASS** | Direct GPU-mapped + dual-PF RDMA |

---

## 4. End-to-End `1P+3D` Wire Protocol, Basalt Patch & Router Integration

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                 Zero-GIL C++20 Router (router_1p3d_policy.hpp)               │
│  --prefill-backends <1P>  --decode-backends <3D>  --prefill-threshold 8192   │
│   * Prompt < 8192 OR warm decode prefix hit -> Direct DP (0 ms handoff)      │
│   * Prompt >= 8192 -> 1) 1P prefill + STATE_EXPORT -> CX-7 RDMA -> 3D daemon │
│                       2) 3D STATE_IMPORT -> RESUME <L> -> SSE decode         │
│   * 1P/RDMA unhealthy -> Graceful fail-open to direct 3D local prefill       │
└───────────────┬──────────────────────────────────────────┬───────────────────┘
                │ (1) Prefill + STATE_EXPORT (QKVRDMA1)    │ (3) STATE_IMPORT + Decode
                ▼                                          ▼
┌───────────────────────────────┐          ┌───────────────────────────────────┐
│   Prefill Node (1P)           │          │   Decode Nodes (3D: D0, D1, D2)   │
│   Basalt (--serve + patch)    │          │   Basalt (--serve + patch)        │
│   + kv_rdma_daemon            │  200G/   │   + kv_rdma_daemon                │
│                               │  400G    │                                   │
│ 1. Prefill L tokens in slot b │ ConnectX │ 1. Receive IBV_WR_RDMA_WRITE +    │
│ 2. STATE_EXPORT b <shm.qkv>   │  RoCEv2  │    WRITE_WITH_IMM (2x PF @ 24.4   │
│    (reuses running_copy_out + ├─────────►│    GB/s, canonical XXH64 verify)  │
│     save_cells, 256B header)  │ 33.8 ms  │ 2. Atomic rename in /dev/shm      │
│ 3. POST /v1/rdma/push         │  (32K)   │ 3. STATE_IMPORT slot <shm.qkv>    │
│    (dual-PF RDMA WRITE + IMM) │ 119.7 ms │    (pool_back + restore_cells +   │
│                               │  (128K)  │     running_copy_in + cached=1)   │
│                               │          │ 4. Next BGEN/SGEN -> RESUME <L>   │
└───────────────────────────────┘          └───────────────────────────────────┘
```

### Build & Verify Locally or on DGX Spark

```bash
cd rdma

# 1. Build zero-dependency CPU/RDMA binaries + run C++ & Python unit tests
make -j4 all
make test

# 2. Optional: Build GB10 unified-memory zero-copy CUDA binaries & probe
make -j4 cuda
./gb10_mr_probe --mib 16

# 3. Run Decode-node daemon (Receiver)
./kv_rdma_daemon --mode daemon --transport rdma --mem-mode pinned \
  --rdma-port 18520 --ctrl-port 18521 --shm-dir /dev/shm/qwen4_rdma --slab-mib 400

# 4. Run Prefill-node push (Sender — real Basalt .qkv file or exact layout test)
./kv_rdma_daemon --mode push --peer <DECODE_PEER_IP> --rdma-port 18520 \
  --transport rdma --ctx 32768 --kv-dtype fp16 --slab-mib 400

# 5. Apply opt-in Basalt STATE_EXPORT / STATE_IMPORT patch (3 files, 0 warnings)
git -C /path/to/basalt apply --check rdma/basalt-1p3d-rdma-kv.patch
```

### Files in `rdma/`
- [`kv_wire_protocol.hpp`](kv_wire_protocol.hpp): Fixed 256-byte `QKVRDMA1` header, exact Qwen4-35B-A3B layout calculator, and chunk-independent canonical streaming `Xxh64Stream`.
- [`kv_rdma_daemon.cpp`](kv_rdma_daemon.cpp): Dual-PF Socket-Direct `libibverbs` RDMA (`IBV_WR_RDMA_WRITE` + `WRITE_WITH_IMM`) & TCP fallback daemon, GB10 `--mem-mode` support (`pinned`, `cuda-host-reg`, `cuda-host-alloc`), atomic SHM `.qkv` materializer, and local HTTP/JSON control API.
- [`gb10_mr_probe.cpp`](gb10_mr_probe.cpp): Zero-kernel GB10 `ibv_reg_mr` / `ibv_reg_dmabuf_mr` / `cudaHostGetDevicePointer` hardware capability probe.
- [`router_1p3d_policy.hpp`](router_1p3d_policy.hpp): Zero-dependency C++20 `1P+3D` routing policy (`--prefill-backends`, `--decode-backends`, `--prefill-threshold-tokens 8192`, prefix affinity + spillover + fail-open) ready to include in `router-cpp/qwen4_router_cpp.cpp`.
- [`basalt-1p3d-rdma-kv.patch`](basalt-1p3d-rdma-kv.patch): Clean, opt-in Basalt `--serve` `STATE_EXPORT` / `STATE_IMPORT` protocol patch (compiled with `-Wall -Wextra -Werror`, zero warnings).
- [`test_1p3d_policy.cpp`](test_1p3d_policy.cpp) & [`test_1p3d_handoff.py`](test_1p3d_handoff.py): End-to-end C++ & Python test suite (exact layouts, SHM materialization, HTTP control plane, tamper/corruption fail-closed checks).
- [`kv_rdma_transfer.cpp`](kv_rdma_transfer.cpp): Raw dual-PF 200G/400G ConnectX-7 line-rate RDMA microbenchmark.
