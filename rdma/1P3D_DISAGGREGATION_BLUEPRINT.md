# 400G ConnectX-7 `libibverbs` RDMA KV-Cache Transfer & `1P+3D` Disaggregation Blueprint

Zero-dependency `libibverbs` RC RDMA peer-to-peer KV-cache transfer tool (`kv_rdma_transfer.cpp`) and engineering blueprint for live **1-Prefill + 3-Decode (`1P+3D`)** disaggregated Qwen4-35B-A3B serving over NVIDIA ConnectX-7 RoCEv2 on a 4x DGX Spark cluster.

---

## 1. ConnectX-7 Hardware Physics on NVIDIA DGX Spark (Socket Direct Discovery)

Inspection of the DGX Spark `MT2910 [ConnectX-7]` PCIe fabric (`/sys/bus/pci/devices/*/current_link_{speed,width}`) reveals a critical hardware nuance for maximizing RoCEv2 KV transfer throughput:

- Each DGX Spark has **2 physical 200 Gb/s QSFP112 ports** (`400 Gb/s` aggregate node fabric in a 4-node ring/mesh).
- Each physical 200 Gb/s QSFP112 port is wired in **Socket Direct** mode across **two PCIe Gen5 x4 root complexes** (`32.0 GT/s x4` each, exposing 4 `ibv_device` HCAs per node: two PFs per physical QSFP cable, all using IPv4 **RoCEv2 GID index 3**).
- **Smoking Gun**: Driving a single `libibverbs` HCA on a 200 Gb/s link is bottlenecked by one PCIe Gen5 x4 root at **`13.95 GB/s` (`111.6 Gbps`)** — leaving **44% of the physical 200 Gb/s wire unused**.
- **Solution**: `kv_rdma_transfer` automatically discovers all active RoCEv2 HCAs, auto-pairs matching `/24` subnets across peers, and stripes multi-QP `IBV_WR_RDMA_WRITE` across **both Socket Direct PFs simultaneously**, saturating **`24.51 GB/s` (`196.1 Gbps` = `98.05%` of physical 200 Gb/s line rate)** — a **`+75.7%` speedup** over single-HCA RDMA!
- In a `1P+3D` ring, the Prefill node simultaneously transmits out **both** physical QSFP112 ports (Port 0 → Decode Peer A at `24.51 GB/s` + Port 1 → Decode Peer B at `24.51 GB/s`) for **`~49.0 GB/s` (`~392 Gbps`) aggregate KV egress**.

---

## 2. Verified Live Peer-to-Peer RDMA KV-Cache Benchmark Results

Measured live between two DGX Spark nodes over ConnectX-7 RoCEv2 (GID index 3, 4 QPs/HCA, 4 MiB WR chunks, `max_inflight=16`, zero GPU usage on receiver, receiver memory poisoned with `0xA5` prior to transfer, 64-bit order-sensitive checksum verified end-to-end):

| Context / Workload | Payload Size | Topology | Transfer Latency | Measured BW (GB/s) | Wire Rate (Gbps) | Checksum | vs. Cold Prefill (30–120 s) |
|---|---:|---|---:|---:|---:|:---:|---:|
| `32K` FP16 KV (single PF baseline) | `2.500 GiB` | 1x PF (PCIe Gen5 x4 cap) | `192.38 ms` | `13.95 GB/s` | `111.6 Gbps` | **PASS** | ~78x faster |
| **`32K` FP16 KV (full-resident, 0 wrap)** | **`2.500 GiB`** | **2x Socket-Direct PF** | **`109.65 ms`** | **`24.48 GB/s`** | **`195.9 Gbps`** | **PASS** | **~137x faster** |
| **`128K` FP16 KV** | **`10.000 GiB`** | **2x Socket-Direct PF** | **`438.23 ms`** | **`24.50 GB/s`** | **`196.0 Gbps`** | **PASS** | **~68x faster (vs ~30 s)** |
| **`256K` FP16 KV** | **`20.000 GiB`** | **2x Socket-Direct PF** | **`876.33 ms`** | **`24.51 GB/s`** | **`196.0 Gbps`** | **PASS** | **~68x faster (vs ~60 s)** |
| **`512K` FP16 KV** | **`40.000 GiB`** | **2x Socket-Direct PF** | **`1,752.52 ms`** | **`24.51 GB/s`** | **`196.1 Gbps`** | **PASS** | **~68x faster (vs ~120 s)** |
| **Qwen4-35B-A3B Exact `1M` Hybrid KV+GDN** | **`21.312 GiB`** | **2x Socket-Direct PF** | **`933.83 ms`** | **`24.51 GB/s`** | **`196.0 Gbps`** | **PASS** | **>100x faster (sub-1s 1M KV!)** |

*Note on Qwen4-35B-A3B hybrid architecture footprint:* Because Qwen4-35B-A3B (`kA3b`) uses **10 QSA attention layers + 30 Gated DeltaNet (GDN) recurrent layers**, its true FP16 KV + indexer growth is only **`21.25 KiB/token`** plus a **constant `~62.8 MiB` GDN recurrent state** (independent of context length):
- `32K` ctx: `~0.73 GiB` → **`~32 ms`** over 200G CX-7 RDMA
- `128K` ctx: `~2.70 GiB` → **`~118 ms`**
- `256K` ctx: `~5.33 GiB` → **`~234 ms`**
- `512K` ctx: `~10.60 GiB` → **`~465 ms`**
- `1,048,576` (`1M`) ctx: **`21.31 GiB`** → **`933.83 ms`** (measured directly above!)

### Build & Run `kv_rdma_transfer`

```bash
cd rdma
make    # g++ -O3 -std=c++20 -mcpu=native -Wall -Wextra -Wpedantic -pthread -o kv_rdma_transfer kv_rdma_transfer.cpp -libverbs

# Receiver (Decode Node):
./kv_rdma_transfer --mode server --port 18515 --devs auto

# Sender (Prefill Node):
./kv_rdma_transfer --mode client --peer <DECODE_PEER_IP> --port 18515 --devs auto \
  --max-links 2 --total-mib 10240 --slab-mib 512 --chunk-mib 4 --qps-per-link 4
```

---

## 3. Basalt KV-Cache Memory Layout & `1P+3D` Disaggregation Blueprint

Code inspection of Basalt's `qwen4exp` runtime (`include/basalt/core/checkpoint_transfer.hpp`, `include/basalt/core/pooled_kv.hpp`, `include/basalt/core/conversation_store.hpp`, `src/models/qwen4exp/conversation/conversation_snapshot.cpp`, `src/models/qwen4exp/conversation/conversation_state.cpp`) shows that **90% of the state extraction & restoration machinery required for `1P+3D` disaggregated prefill→decode ALREADY exists in Basalt**:

### A. Exact Serialized State Anatomy (`SavedConversation`)
Every active Qwen4-35B-A3B session maps cleanly to two deterministic byte layouts:

1. **Constant-Size Recurrent State (`ConversationCheckpoint`, ~62.84 MiB total regardless of context length):**
   - `state_a` (`ss.gdn_state`): 30 GDN layers × `((128 × 32 × 128) + (8192 × 3)) × 4 B` = **`65,863,680 B`** (`62.81 MiB`).
   - `state_b` (`ss.ple_hist`): Per-Layer Embedding rolling n-gram history (`NG_HIST × ple_hc_dim × 4 B`).
   - `state_c` (`st.idx_tail`), `state_d` (`st.idx_dead`), `state_e` (`st.idx_block_pos`): Per-QSA-layer indexer tail & block counters (`~20 KiB` total across 10 QSA layers).
2. **Paged Attention KV + Indexer Keys (`ConversationKv`, `21.25 KiB/token` in FP16):**
   - Per QSA layer (`j ∈ [0, 10)`):
     - `k_pool`: `[pages][n_head_kv=2][page_size=4][head_dim=256]` FP16 (`10,240 B/tok` across 10 layers).
     - `v_pool`: `[pages][n_head_kv=2][page_size=4][head_dim=256]` FP16 (`10,240 B/tok` across 10 layers).
     - `idx_pooled`: `[upto / 4 + 1][idx_key_dim=128]` FP32 (`1,280 B/tok` across 10 layers).
   - Optional DFlash2 draft layer KV (`include_index = false`).

### B. Zero-Copy GB10 Unified-Memory Hook Points in Basalt

Because DGX Spark GB10 uses **128 GiB unified coherent LPDDR5X** shared between Grace CPU and Blackwell GPU, Basalt's existing `CheckpointBytes` page-locked host pool (`kCheckpointPin` in `checkpoint_transfer.hpp`) can be registered directly with `ibv_reg_mr()` on both Socket-Direct ConnectX-7 PFs with **zero extra host-to-host staging copies**:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                     Zero-GIL C++20 Router (qwen4_router_cpp)                 │
│  Prompt > T_disagg (e.g. >= 16K tok) ──► 1) POST /internal/prefill to 1P     │
│                                      ──► 2) Stream tokens from selected 3D   │
└───────────────┬──────────────────────────────────────────┬───────────────────┘
                │ (1) Prefill chunked @ 16K/step           │ (3) Decode @ 170+ tok/s
                ▼                                          ▼
┌───────────────────────────────┐          ┌───────────────────────────────────┐
│   Prefill Node (1P)           │          │   Decode Nodes (3D: D0, D1, D2)   │
│   Basalt (--prefill 16384)    │          │   Basalt (--max-running 64)       │
│                               │          │                                   │
│ 1. Run prefill up to N tokens │          │ 1. Reserve slot + PooledKv::back()│
│ 2. Layer-pipelined / deferred │  400G    │ 2. Pre-registered RDMA slab MR    │
│    conversation_kv_save() +   │ ConnectX │ 3. Receive IBV_WR_RDMA_WRITE_IMM  │
│    CheckpointDeferral::save() │  RoCEv2  │    (2x Socket-Direct PFs @ 24.5   │
│    into pinned ibv_mr slab    ├─────────►│    GB/s/link, 98% wire rate)      │
│ 3. Dual-PF IBV_WR_RDMA_WRITE  │  118 ms  │ 4. conversation_kv_restore() +    │
│    + final WRITE_WITH_IMM     │  (128K)  │    conversation_checkpoint_restore│
│    carrying session_id + CRC  │          │ 5. Immediately enter decode loop  │
└───────────────────────────────┘          └───────────────────────────────────┘
```

### C. Step-by-Step Integration Plan (4 Minimal Basalt Patches)

1. **Register `CheckpointBytes` Slab with `libibverbs` (`src/core/checkpoint_transfer.cpp`)**:
   - Allocate a shared `2 GiB` (`1 GiB` per Socket-Direct PF) 2 MiB-aligned `RdmaKvTransport` arena on startup when `--rdma-kv-port <PORT>` is enabled.
   - Expose `rdma_push_conversation(peer_id, const SavedConversation&, uint64_t session_id)` and `rdma_recv_conversation(uint64_t session_id, SavedConversation&)`.
2. **Add Two Internal Engine Commands (`src/program/serve/commands.cpp` & `serve/server.py`)**:
   - `PREFILL_PUSH <prompt_tokens> <target_decode_peer> <session_id>`: Runs prefill on 1P, captures `conversation_snapshot_save()` (already validates geometry & format via `kConversationFormat` + `geometry_key`), pushes `ConversationKv` + `ConversationCheckpoint` via dual-PF `IBV_WR_RDMA_WRITE_WITH_IMM`, and returns the first sampled token + `transfer_ms` + `crc64`.
   - `DECODE_MOUNT <session_id>`: Looks up the already-landed `SavedConversation` in the receiver's RDMA ring, runs `conversation_snapshot_restore()` into an admitted `PooledKv` slot (`PooledKv::back(upto, shared_pool)`), and immediately streams SSE tokens with zero prefill stall!
3. **Layer-by-Layer Overlap Optimization (Sub-20 ms Effective Handoff)**:
   - Instead of waiting for all 40 layers of prefill to finish before sending, trigger `IBV_WR_RDMA_WRITE` for QSA layer `j` (`j = 0..9`) immediately after layer `4j + 3` finishes prefilling on 1P.
   - At `128K` context (`2.70 GiB` Qwen4 hybrid KV), `10` QSA layers transmit in **`118 ms`** total — completely hidden behind the `~15–25 s` prefill compute! Only the final `~63 MiB` GDN recurrent checkpoint (`~2.6 ms` over dual-PF 200G!) lands after layer 39 completes.
4. **Router Policy (`qwen4_router_cpp`)**:
   - Short prompts (`< 8K` tokens): Stay on local unified `DP=4` path (`0 ms` handoff overhead, full 4-node decode capacity = `256` slots).
   - Long-context prefill bursts (`>= 16K` tokens) while decode slots are active: Route prefill to dedicated `1P` node → RDMA handoff to least-loaded `3D` node → eliminates **100% of decode ITL spikes** on the 3 decode Sparks while adding only `~32–465 ms` handoff latency (`<1%` of cold prefill time).
