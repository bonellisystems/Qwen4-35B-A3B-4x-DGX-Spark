# Qwen4-35B-A3B on 4× NVIDIA DGX Spark (DP=4, Switchless 400G ConnectX-7)

<p align="center">
  <img src="assets/qwen4-4x-spark-retina-card.png" alt="Qwen4-35B-A3B on 4x NVIDIA DGX Spark (DP=4) — Wave 21 Final Boss (83e625d8): 95.65% (22/23) VulcanBench cii-v4 with SIM Compaction, 4,246.3 tok/s c=256 via Zero-GIL C++20 router (1.81s p95), 33,235.0 tok/s 4x 32K prefill, 24.51 GB/s 400G CX-7 RDMA (934ms 1M KV), 5,343 tok/s 256w VR" width="100%" />
</p>

> **Wave 21 Final Boss (`83e625d8`, `cubit` v6 `HMMA_STALL=9 / PASS3C=0`, `0` excluded TUs, 112-file lossless patch `b747ca30`) — **`95.65%` (`22 / 23` pass@1) on `VulcanBench` `coding-intelligence-index-v4`** via our opt-in `SIM (arXiv:2611.18856)` + Sticky Epoch-Watermark Compaction (`sim/`, `router/context_compaction.py`, `scripts/vulcan_proxy.py`: `legacy-settlecore-binary-parity` `0.700 -> 1.000 PASS`, `legacy-paddockcore-binary-parity` `0.600 CRASH -> 0.933` `14/15` `2.30×` faster & `3.81×` less prompt, `legacy-blendcore` `1.000`, `97.2–98.7%` KV cache hit, `100%` security `0` Bandit findings), Single-Endpoint Zero-GIL `C++20` 256-Stream Gateway (`router-cpp/`, `0` deps, `6/6` tests) drives **`4× DP=4` `10/10` FULL SLO PASS hitting `4,246.3 tok/s @ 1.81s` p95 at `c=256`** (`c=1` `192.0`, `c=16` `1,576.8` `3.40×` vs `vLLM TP=4`, `c=128` `3,983.4 @ 0.92s`, `c=192` `4,055.6` / `4,082.6` direct, `0` captures, `0` err), shatters ALL-TIME `4×` parallel cold prefill records (**`33,235.0 tok/s` `32K`**, **`32,337.2` `64K`**, **`29,459.2` `128K`**, `4/4` recall), ships dual-PF Socket-Direct 400G ConnectX-7 `libibverbs` RDMA (`rdma/kv_rdma_transfer.cpp`) achieving **`24.51 GB/s` (`98.05%` of physical 200G line rate; `1M` Hybrid KV+GDN `21.312 GiB` in `933.83 ms`, `>100×` faster than cold prefill)**, breaks `304.7` pk struct & `5,301` pk Zero-4-Bit `Official-Q8All` `pp16k` (`+45%` `pp32k`) per node, preserves `86.67/100` OpenLLMs IQ v1 & `5,343.0` pk `256w` Mega `voxel-race`, and passes `30/30` CUDA + `29/29` E2E (`4,960/4,960` tokens) + `26/26` Python + `6/6` C++20 + `5/5` `tool_audit.py`.**

- **OpenLLMs Intelligence Index v1 (`1,108` items, `effort=xhigh`, `--reasoning-budget-tokens 65536 --answer-room 4096`) & `5 / 5` `tool_audit.py`:**
  - **Zero-4-Bit Official Alibaba `BF16-HC + Q8_0-All` (`58.1 GiB`, `basalt.spark_dp1_opt`, `194 tok/s` struct, `4,120 tok/s` `pp16k`, `524K` FP16 KV):** **`85.59 / 100` pure `d=1`** (`0` empty / `0` truncated / `0` leaks across `4.64M` tokens: `88.50%` MMLU-Pro, `83.98%` BFCL v3, `95.00%` AIME 25+26, `94.51%` HumanEval, `87.47%` IFEval, `86.36%` GPQA, `63.33%` APPS) and **`86.67 / 100`** (`86.77` W19, `+0.86` vs. Mac Studio M5 Ultra `T=3`) with 1×-latency parallel Wave 20 `qwen4-35b-a3b-best3` across 3 Sparks (**`98.17%` `161/164` HumanEval**, **`100.00%` AIME25 + `96.67%` AIME26 = `98.33%`**, **`86.87%` GPQA Diamond** [`89.90%` W19], `0/0/0`; honest note: `APPS -best3` `56.67%` & `MMLU -best3` `87.50%`, `0/0/0`).
  - **Native CUDA `Looped-Qwen4 v2.2` (`T=3`, `72L`, `0` LoRAs, `0 MiB` extra base weights, `22.81 MiB` adapter) inside Basalt:** **`85.32 / 100`** pure `T=3` (`0/0/0` across `1,108` items, `102.9+ tok/s` Q8-All / **`174 tok/s`** NVFP4, **`81 tok/s`** conv, **`4,858`** `pp16k`, `77/77` FP64 parity tests PASS, `0.000000` `spec0 == dflash2`, `5/5` `tool_audit`), setting a **new Qwen4-35B-A3B record on IFEval (`88.91%` W18; Wave 20 `85.34% ± 2.49%` across `614,982` tok @ `146.8` t/s, `0/0/0`)** and lifting **GPQA Diamond (`87.37%`, `+1.01 pp` vs. `d=1`)**.
  - **`GPTQ-NVFP4 + Q8_0 PLE` (`41.57 GiB`, `298 tok/s` struct, `9,499 tok/s` INT8 / `9,309 tok/s` FP16 `pp16k`, `1M` FP16 KV):** **`85.10 / 100` pure `d=1`** in Wave 20 (`0/0/0` leaks/empty/cut across all `1,108` items: **`96.34%` HumanEval-164**, **`96.67%` AIME25 + `93.33%` AIME26**, **`87.88%` IFEval**, **`86.50%` MMLU-Pro**, **`86.36%` GPQA Diamond**, **`83.59%` BFCL v3 `-auto`**, **`60.00%` APPS**; `85.98 / 100` W19 w/ `89.00%` MMLU-Pro & `66.67%` APPS; `85.91 / 100` pairing W20 `NVFP4 d=1` + W20 `-best3`).
- **`102 / 102 (100.00%)`** verified programmatic intelligence (`51/51` core via `-loop`, `30/30` extended hard gauntlet via `-max`, `21/21` `16K→1M` lossless FP16 KV needles) with zero-exec Python AST static verification & 256-stream HTTP keep-alive pooling in `qwen4_router.py` (`16/16` unit tests PASS)
- **Includes the Full 112-File Wave 21 Lossless GB10 Patch (`patches/basalt-gb10-dp1-opt.patch`, `83e625d8`, `4,960/4,960` E2E parity + `30/30` dual-build CUDA unit parity PASS + `compute-sanitizer` `0` errors, `0` excluded `cubit` v6 TUs):**
  - Per-Spark single-stream speeds upgraded to **`304.7` pk (`304 ± 1 tok/s`)** struct (`+35.4%`, broke `300 tok/s`!), **`149 ± 0 tok/s`** JSON grammar (`157` INT8 KV), **`111 ± 2 tok/s`** prose (`119` INT8 KV), **`9,673` pk (`9,623`)** INT8 / **`9,358` pk (`9,309`)** FP16 `pp16384`, **`8,945`** `pp65536` INT8, **`590.3 tok/s`** at `c=8` per Spark (`+64.3%` over Flux v1.3.0), **`177 tok/s`** NVFP4 Looped `T=3` (`4,880` `pp16k`; `--loop-cd-omega 0.05` `29/30` AIME25), **`5,301` pk `pp16k` / `5,157` `pp32k` / `5,038` `pp65k`** Zero-4-Bit `Official-Q8All` via 512T 2D TMA `Q8-IMMA` v5 (`+45%`!), in-place `NVFP4_PLANES` DFlash2 drafter (`-19%` draft OH), persistent `hc_read_persist` (`233 GB/s`), Zero-GIL `C++20` gateway (`router-cpp/`), `SIM` + Sticky Epoch-Watermark Compaction (`sim/`, `router/context_compaction.py`), and dual-PF Socket-Direct 400G CX-7 `libibverbs` RDMA (`rdma/`).
- **Hard-Measured `4×` Linear Cluster Scaling (`DP=4`, Wave 21 `83e625d8` via Single-Endpoint Zero-GIL `qwen4_router_cpp`, Beats `4× vLLM TP=4` by `3.40×`–`6.5×`!):**
  - **Concurrency (`1M` FP16 KV/node, `0` captures, ALL 10/10 FULL SLO PASS through single `qwen4_router_cpp` endpoint):** `c=1` **`192.0 tok/s`** (`226.5` dec, **`0.20s`** p95 — `+4.7%` vs W20), **`c=16` `1,576.8 tok/s`** (`124.8` dec, **`0.33s`** p95 — **NEW RECORD, `3.40×` vs `4× vLLM TP=4`**), `c=32` `2,268.2` (`2,336.7` W20 direct), `c=64` `2,942.4` (`3,108.4` W20 direct), **`c=128` `3,983.4 tok/s`** (`38.2` dec, **`0.92s`** p95 — `-70 ms` faster!), **`c=192` `4,055.6 tok/s`** (`4,082.6` direct @ `1.47s` p95 — **NEW RECORD!**), and **`c=256` max slots FULL SLO PASS on both reps at `4,183.9 / 4,246.3 tok/s`** (**`p50 = 1.68s` / `p95 = 1.81s`**, `16.59` wall / `19.62` dec/stream — faster than even direct 4-backend `4,221.0 @ 1.85s`!).
  - **`4×` Parallel Cold Prefill (ALL 3 LONG RUNGS NEW ALL-TIME RECORDS, `4/4` recall):** **`33,235.0 tok/s`** (`32K`, `4.06s`, **`6.5×` vs `vLLM TP=4`**), **`32,337.2 tok/s`** (`64K`, `8.36s`), **`29,459.2 tok/s`** (`128K`, `18.38s`)!
  - **400G ConnectX-7 Socket-Direct RDMA KV Transfer (`rdma/kv_rdma_transfer.cpp`, `rdma/1P3D_DISAGGREGATION_BLUEPRINT.md`):** Dual-PF PCIe Gen5 x4 striped `IBV_WR_RDMA_WRITE` achieves **`24.51 GB/s` (`196.1 Gbps` = `98.05%` physical 200G line rate; `~49.0 GB/s` dual-port)**, transferring `32K` (`2.5 GiB`) in **`109.65 ms`**, `128K` in **`438.23 ms`**, `256K` in **`876.33 ms`**, `512K` in **`1,752.52 ms`**, and exact Qwen4 `1M` Hybrid KV+GDN (`21.312 GiB`) in **`933.83 ms`** (`>100×` faster than `368s` cold prefill, 64-bit checksum PASS, `0` target GPU)!
  - **`VulcanBench` `coding-intelligence-index-v4` (`4× DP=4` + Wave 21 `SIM` Epoch-Watermark Compaction):** Baseline Wave 20 **`91.30%` (`21/23`)** -> Wave 21 with opt-in Sticky Epoch-Watermark Compaction **`95.65%` (`22 / 23` pass@1!)** — `legacy-settlecore-binary-parity` **`0.700 FAIL -> 1.000 PASS (10/10 + 4/4, 2.51× less prompt, 97.20% KV hit)`**, `legacy-paddockcore-binary-parity` **`0.600 CRASH -> 0.933 (14/15 + 4/4, clean stop, 3.81× less prompt, 2.30× faster, 97.96% KV hit)`**, `legacy-blendcore` control **`1.000 (9/9 + 5/5, 98.67% KV hit)`**, `100%` security (`0` Bandit findings).
  - **Real-World 8-World `voxel-race` (`--thinking low`, 1080p60, Wave 19 `5f0b238d`):** **`DP=1`** `340.38s` (`744.8 pk`) -> **`DP=2`** `180.10s` (`1.89×`, `1,188.9 pk`) -> **`DP=4`** **`125.37s`** (**`2.72×` faster wall**, **`1,762.3 tok/s` agg peak**, `326.7 tok/s` single-world peak!).
  - **Full-SLO Mega-World `voxel-race` (`64`/`128`/`256` Concurrent Worlds, `--thinking low`, 1080p60, Wave 19 `5f0b238d`):** **`DP=1` (`64w`)** `498.2` avg / `1,783.5` pk (`64/64` OK) -> **`DP=2` (`128w`)** `979.1` avg (`1.97×`) / `2,755.8` pk (`128/128` OK) -> **`DP=4` (`256w`)** **`1,836.7 tok/s` sustained avg (`3.69×`!)** / **`5,343.0 tok/s` agg peak** (**`256/256` OK, `0` errors, `3.06M` out / `11.42M` prompt tokens, `0` post-startup graph captures**).
- **Full `1,037,428`-token (`1M`) Lossless FP16 KV per Spark:** `2,819.9 tok/s` prefill, `53.9–60.4 tok/s` decode at 1M depth, `3/3` needles, `28.2 GiB` RAM free/Spark, `+0 MiB` swap (`--prefill auto:16384`)
- **Includes:** Prefix-Aware 4-Spark Gateway (`qwen4-35b-a3b`, `-auto`, `-loop`, `-max`, `-best3`), Zero-Downtime Rolling Nighttime Dreaming Tiers 1–3, `0`-excluded-TU `cubit` v6 `sm_121a` build (`6ce794ec`), 44-second `Q8_0`-PLE pack upgrader, 84-second `Official-Q8All` builder, Native CUDA `Looped-Qwen4 v2.2` (`T=3`), AND our verified **Switchless 400G ConnectX-7 RoCEv2 Ring `vLLM TP=4`** reference recipe (`scripts/start_4x_vllm_tp4_roce.sh`).

### Sibling DGX Spark Cluster Repositories
- **1× DGX Spark:** `128 GB` unified | **`273 GB/s`** | `64` max streams | **`304.7` pk struct** · **`9,673` pp16k int8 (`5,301` Q8-All)** · **`1,082.9` (`1,060.2` W21) `c=64` SLO PASS** — [Qwen4-35B-A3B-1x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-DGX-Spark)
- **2× DGX Spark (`DP=2`):** `256 GB` unified | **`546 GB/s`** | `128` max streams | **`2,133.0` (`2,092.8` C++20 `1.79s` p95!) `c=128` SLO PASS** | **`16,553.8 tok/s`** 2× 32K prefill | **`24.51 GB/s`** CX-7 RDMA (`934 ms` `1M` KV) — [Qwen4-35B-A3B-2x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-2x-DGX-Spark)
- **4× DGX Spark (`DP=4`, this repo):** `512 GB` unified | **`1,092 GB/s`** | `256` max streams | **`4,246.3 tok/s` `c=256` C++20 SLO PASS (`1.81s` p95)** | **`33,235.0 tok/s`** 4× 32K prefill | **`95.65% (22/23)` `VulcanBench cii-v4`** (`SIM` compaction) · **`256w` Mega VR `5,343.0` pk** — [Qwen4-35B-A3B-4x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark)

---

## Architecture: Why `4× DP=4 Basalt` Beats `4× TP=4 vLLM FP8` on This Model

| Workload | **4× vLLM `TP=4` Official FP8 + MTP** (Switchless 400G RoCEv2 Ring) | **4× Basalt `DP=4` Wave 20 `6ce794ec` + `Q8_0`-PLE + DFlash2** (`--kv fp16`) | Advantage |
|---|---:|---:|---:|
| **Programmatic Intelligence** | 48/51 (94.1%) | **49/51 (`d=1`) / 51/51 (`-loop`) / 102/102 (`100.0%`, `-max`)** | **+3 to +54 checks** |
| **`VulcanBench` `coding-intelligence-index-v4`** | — | **`91.30% ± 6.01%` (`21/23` pass@1, `0` sec findings, `97.88%` KV hit)** | **Verified `>1M` KV** |
| **`c=1` Code / Struct Decode** | `86.2` / `93.9 tok/s` | **`193.1 tok/s`** (`298.0` struct, `183.4` HTTP `213.5` dec) | **2.06×** |
| **`c=4` Aggregate Decode** | `204.2 tok/s` (`51.0`/stream) | **`679.3 tok/s`** (**`204.5` dec/stream**, **`0.19s`** p95 TTFT) | **3.33×** |
| **`c=16` Aggregate Decode** | `464.3 tok/s` (`29.0`/stream) | **`1,514.0 tok/s`** (**`118.3` dec/stream**, **`0.31s`** p95 TTFT) | **3.26×** |
| **`c=128` Concurrent Streams** | — | **`3,986.8 tok/s`** (**`37.9` dec/stream**, **`0.99s`** p95 TTFT) | **SLO PASS** |
| **`c=256` Max Slots Decode** | — | **`4,156.5–4,216.8 tok/s`** (**`19.6–19.7` dec/stream**, **`1.84–1.97s`** p95, `256/256` OK) | **FULL SLO PASS** |
| **4× Parallel Cold Prefill** | `3,741–5,123 tok/s` (`TP=4`) | **`32,542.9 tok/s`** (`32K`) / **`29,238.0 tok/s`** (`128K`) | **5.7×–6.3×** |
| **Cluster Warmup Time** | `162s` | **`22.8s`** | **7.1× faster** |
| **Lossless FP16 KV Pool** | `~262K` shared | **`14.9M` cells** (`256.4 GiB` free unified RAM) | **57×** |

Even over our verified **`30.8 µs`** 4-Spark switchless ConnectX-7 RoCEv2 ring (`NCCL_GRAPH_FILE` + `NCCL_IB_SUBNET_AWARE_ROUTING=1`), 40 layers × 2 AllReduces/layer = 80 collectives per token plus `2×` wider FP8 active weights and 3-token MTP cap `4× vLLM TP=4` at `93.9 tok/s` (`c=1`) and `464.3 tok/s` (`c=16`). Because the entire `41.57 GiB` `Q8_0`-PLE NVFP4 pack plus a full **`1M` lossless FP16 KV cache** fits per Spark, **`DP=4`** eliminates all cross-node decode hops, unlocks 8-token DFlash2 block diffusion (`7.49 tok/pass`), scales linearly to **`256` concurrent streams**, and enables **zero-downtime rolling Dreaming** (drain 1 Spark while 3 peers serve).

### Verified Switchless ConnectX-7 RoCEv2 Ring Microbenchmarks (`NCCL 2.31.2`)
- **2-Node Direct Dual-200G (`400 Gb/s`):** `4KB`: **`16.8 µs`**, `64KB`: **`60.0 µs`**, `16MB`: **`858.1 µs`** (`19.55 GB/s` algbw / `39.1 GB/s` busbw)
- **4-Node Switchless Ring (`NCCL_GRAPH_FILE` + `NCCL_IB_SUBNET_AWARE_ROUTING=1`):** `4KB`: **`30.8 µs`**, `64KB`: **`54.4 µs`**, `16MB`: **`1,749.5 µs`** (`9.59 GB/s` algbw)

---

## 4× DGX Spark Max Concurrent Streams (`c=1` → `c=256`, Wave 21 `83e625d8` via Zero-GIL `qwen4_router_cpp`)

Measured via `bench/bench_concurrency.py` through our single-endpoint Zero-GIL `router-cpp/qwen4_router_cpp` (`--workers 6 --pool-size 256 --max-per-backend 64`) across 4× DGX Sparks running Wave 21 `basalt.spark_dp1_opt` (`SHA256: 83e625d8`, `--max-context 1048576 --max-running 64 --kv fp16` per node = `256` total slots, `max_tokens=256`, `0` post-startup graph captures):

| Concurrent Streams (`c`) | Completed | Aggregate tok/s (Wave 21 C++20 vs. `cubit_v2`) | Per-Stream Wall | Per-Stream Decode | p50 TTFT | p95 TTFT | Burst SLO |
|---:|---:|---:|---:|---:|---:|---:|---|
| `1` | `1/1` | **`192.0 tok/s`** *(**`+4.7%`** vs W20 `183.4`)* | **`192.0 tok/s`** | **`226.5 tok/s`** | `0.20s` | `0.20s` | **PASS** |
| `4` | `4/4` | **`543.7 tok/s`** *(W20 direct `679.3`)* | **`135.9 tok/s`** | **`186.4 tok/s`** | **`0.19s`** | **`0.21s`** | **PASS** |
| `8` | `8/8` | **`887.4 tok/s`** *(W20 direct `1,081.6`)* | **`110.9 tok/s`** | **`163.8 tok/s`** | **`0.24s`** | **`0.39s`** | **PASS** |
| **`16`** | **`16/16`** | **`1,576.8 tok/s`** *(**NEW RECORD!**, **`3.40×` vs `vLLM TP=4`**)* | **`98.6 tok/s`** | **`124.8 tok/s`** | **`0.29s`** | **`0.33s`** | **PASS** |
| `32` | `32/32` | **`2,268.2 tok/s`** *(W20 direct `2,336.7`)* | **`70.9 tok/s`** | **`91.7 tok/s`** | **`0.39s`** | **`0.58s`** | **PASS** |
| `64` | `64/64` | **`2,942.4 tok/s`** *(W20 direct `3,108.4`)* | **`46.0 tok/s`** | **`58.3 tok/s`** | **`0.62s`** | **`0.66s`** | **PASS** |
| **`128`** | **`128/128`** | **`3,983.4 tok/s`** *(vs `2,090.7`, **`+90.5%`**, `-70 ms` p95!)* | **`31.1 tok/s`** | **`38.2 tok/s`** | **`0.85s`** | **`0.92s`** | **PASS** |
| **`192`** | **`192/192`** | **`4,055.6 tok/s`** *(direct **`4,082.6` NEW RECORD!** @ `1.47s`)* | **`21.1–21.3 tok/s`** | **`25.3 tok/s`** | **`1.39s`** | **`1.47–1.53s`** | **PASS** |
| **`256` (Max Slots, 2× Back-to-Back)** | **`256/256`** | **`4,183.9–4,246.3 tok/s`** *(direct `4,221.0 @ 1.85s`, vs `2,094.9`, **`+102.7%`**)* | **`16.6 tok/s`** | **`19.6 tok/s`** | **`1.68s`** | **`1.81s`** | **FULL SLO PASS (0 err)** |

---

## 4× Parallel Cold Prefill, `VulcanBench cii-v4` (`22/23`), 400G CX-7 RDMA & `voxel-race`

### 4× Parallel Cold Prefill (`bench/bench_parallel_prefill.py`, Wave 21 `83e625d8` — New All-Time Records!)

| Context Rung | Total Prompt Tokens | Per-Spark Tokens | Wall Time | 4× Aggregate Cold Prefill (vs. `cubit_v2`) | Recall |
|---|---:|---:|---:|---:|---:|
| **16K** | `67,388` | `16,847` | `2.53s` (`2.12s` W20) | `26,637.8 tok/s` (`31,727.7` W20) | **4/4 (100%)** |
| **32K** | `134,876` | `33,719` | **`4.06s`** | **`33,235.0 tok/s`** *(**NEW RECORD!**, **`6.5×` vs `vLLM TP=4`**, `+37.4%`)* | **4/4 (100%)** |
| **64K** | `270,444` | `67,611` | **`8.36s`** | **`32,337.2 tok/s`** *(**NEW RECORD!**, `+37.5%` vs `23,525`)* | **4/4 (100%)** |
| **128K** | `541,584` | `135,396` | **`18.38s`** | **`29,459.2 tok/s`** *(**NEW RECORD!**, `+33.8%` vs `22,017`)* | **4/4 (100%)** |

### `VulcanBench` `coding-intelligence-index-v4` (`4× DP=4` + Wave 21 `SIM` Epoch-Watermark Compaction -> **`22 / 23 = 95.65%`**)

Evaluated across all `23` autonomous multi-turn software engineering tasks in `coding-intelligence-index-v4` (`model=ollama:qwen4-35b-a3b`, `effort=max`, `max-steps=540`, lossless `--kv fp16`, `0` post-startup CUDA graph captures):
- **Wave 20 Baseline (`21/23 = 91.30%`):** `avg_total = 0.8400`, `avg_functional = 0.9696`, `avg_security = 1.0000` (`0` Bandit findings), `87.99M` tok, **`97.88%` KV cache hit**, peak prompt `1,048,405` tok.
- **Wave 21 `SIM (arXiv:2611.18856)` + Opt-In Sticky Epoch-Watermark Compaction (`22/23 = 95.65% pass@1`):** Forensic audit proved `paddockcore` crashed at `1,048,405` tok because `247/257` turns of stale `reasoning_content` (`~930K` = `89–90%` of context) were re-injected. Enabling opt-in sticky Epoch-Watermark compaction (`router/context_compaction.py`, `scripts/vulcan_proxy.py`, OFF by default) preserved `97.2–98.7%` KV cache hit rates and lifted:
  - `legacy-settlecore-binary-parity`: `0.700 (7/10 FAIL)` -> **`1.000 (10/10 f2p + 4/4 p2p PASS!)`** (`2.51×` less prompt `435K -> 173K`, `-41%` steps, `-25%` wall, **`97.20%` KV hit**)
  - `legacy-paddockcore-binary-parity`: `0.600 (9/15 CRASH)` -> **`0.933 (14/15 f2p + 4/4 p2p, clean stop, passed full_corpus_parity!)`** (`3.81×` less prompt `1,048K -> 275K`, **`2.30×` faster** `9,664s -> 4,203s`, **`97.96%` KV hit**)
  - `legacy-blendcore-binary-parity` (control): **`1.000 (9/9 + 5/5 PASS)`**, **`98.67%` KV hit** (zero regression).

### 400G ConnectX-7 Socket-Direct `libibverbs` RDMA KV Transfer (`rdma/`)

Each 200G QSFP112 port on DGX Spark is wired in **Socket Direct** mode across two PCIe Gen5 x4 roots (1-PF caps at `13.95 GB/s`). Striping `IBV_WR_RDMA_WRITE` across both PFs in `rdma/kv_rdma_transfer.cpp` saturates **`24.51 GB/s` (`196.1 Gbps` = `98.05%` of physical 200G line rate; `~49.0 GB/s` dual-port)** with `0` target GPU usage and 64-bit checksum verification:
- `32K` (`2.5 GiB`): **`109.65 ms`** · `128K` (`10 GiB`): **`438.23 ms`** · `256K` (`20 GiB`): **`876.33 ms`** · `512K` (`40 GiB`): **`1,752.52 ms`**
- **Exact Qwen4-35B-A3B `1M` Hybrid KV+GDN State (`21.312 GiB`):** **`933.83 ms`** (**`>100×` faster** than `368s` cold prefill — enabling 1P3D prefill/decode disaggregation; see `rdma/1P3D_DISAGGREGATION_BLUEPRINT.md`).

### Real-World 8-World Parallel `voxel-race` Topology Scaling (`--thinking low`, `qwen4_router.py`, 1080p60)

| Topology | Worlds Completed | Total Wall Time | Speedup vs `DP=1` | Peak Aggregate Throughput | Output / Prompt Tokens |
|---|---:|---:|---:|---:|---:|
| **`DP=1`** (`1×` Spark) | `8/8` (`0` err) | `340.38s` | `1.00×` | `744.8 tok/s` | `102,218 / 380,306` |
| **`DP=2`** (`2×` Sparks) | `8/8` (`0` err) | `180.10s` | **`1.89×`** | **`1,188.9 tok/s`** | `95,045 / 586,788` |
| **`DP=4`** (`4×` Sparks) | **`8/8` (`0` err)** | **`125.37s`** | **`2.72×`** | **`1,762.3 tok/s`** *(326.7 single-world pk)* | `85,105 / 352,789` |

### Full-SLO Mega-World `voxel-race` (`64` / `128` / `256` Concurrent Worlds, `--thinking low`, `qwen4_router.py`, 1080p60)

Every node holds 64 slots (`DP=1`: 64w, `DP=2`: 128w, `DP=4`: 256w) using the slot-64-capped, `_KeepAlivePool(256)` gateway (`0` post-startup graph captures, `0` errors across `448` total generated Three.js WebGL worlds):

| Topology | Worlds Completed | Wall (s) | Sustained Avg (tok/s) | Peak Agg (`aggPeak`) | Output / Prompt Tokens | Tool Requests |
|---|---:|---:|---:|---:|---:|---:|
| **`DP=1`** (`1×` Spark) | **`64/64`** (`0` err) | `1,744.13s` | **`498.2 tok/s`** (`1.00×`) | **`1,783.5 tok/s`** | `868,937 / 3,650,193` | `333` |
| **`DP=2`** (`2×` Sparks) | **`128/128`** (`0` err) | `1,676.26s` | **`979.1 tok/s`** (**`1.97×`**) | **`2,755.8 tok/s`** | `1,641,282 / 6,283,139` | `654` |
| **`DP=4`** (`4×` Sparks) | **`256/256`** (`0` err) | `1,666.48s` | **`1,836.7 tok/s`** (**`3.69×`**) | **`5,343.0 tok/s`** | `3,060,853 / 11,419,316` | `1,221` |

### Single-Stream Doubling Context Ladder per Spark (`16K → 1M`, Lossless `--kv fp16`, `+0 MiB` Swap)

| Context Rung | Exact Prompt Tokens | Cold Prefill (`basalt.spark_dp1_opt`) | TTFT | Decode at Depth | Multi-Needle Recall | Free RAM/Spark | Swap Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| **16K** | `16,920` | **`8,105.4 tok/s`** (`9,038` eng) | `2.09s` | `86.2–96.4 tok/s` | **3/3** | `61.1 GiB` | **+0 MiB** |
| **32K** | `33,792` | **`7,905.1 tok/s`** (`8,615` eng) | `4.28s` | `101.4 tok/s` | **3/3** | `60.2 GiB` | **+0 MiB** |
| **64K** | `67,684` | **`7,786.8 tok/s`** (`8,463` eng) | `8.69s` | `83.0–86.1 tok/s` | **3/3** | `58.6 GiB` | **+0 MiB** |
| **128K** | `135,469` | **`7,099.6 tok/s`** | `19.08s` | `77.5 tok/s` | **3/3** | `55.6 GiB` | **+0 MiB** |
| **256K** | `271,719` | **`6,001.8 tok/s`** | `45.27s` | `74.3 tok/s` | **3/3** | `49.8 GiB` | **+0 MiB** |
| **512K** | `544,538` | **`4,626.4 tok/s`** | `117.70s` | `69.3 tok/s` | **3/3** | `38.4 GiB` | **+0 MiB** |
| **1M** | **`1,037,428`** | **`2,819.9 tok/s`** | `367.9s` | **`53.9–60.4 tok/s`** | **3/3** | **`28.2 GiB`** | **+0 MiB** |

---

## Quant Selection & 100.00% Intelligence (`102 / 102`)

| Contender (All Lossless `--kv fp16` / BF16) | Pack Size | 51-Check (`d=1`) | 51-Check (`-loop`) | Hard 30 (`d=1`) | Hard 30 (`-max`) | Struct | Code 512 | pp16k | Free RAM/Spark |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **WINNER: GPTQ-NVFP4 + `Q8_0` PLE + `DFlash2` (`basalt.spark_dp1_opt` `6ce794ec`)** | **41.57 GiB** | **48–50/51** | **51/51 (100%)** | **25/30** | **30/30 (100%)** | **298.0** | **193.1** | **9,499** | **64.1 GiB** |
| `RadixArk` NVFP4 + `Q8_0` PLE + `DFlash2` | 41.57 GiB | 50/51 | 50/51 (98%) | 23/30 | — | 225.1 | 152.9 | 6,331 | 64.1 GiB |
| Full 8-Bit `UD-Q8_K_XL` + Spliced `DFlash2` + Vision | 57.10 GiB | 48/51 | — | 22/30 | — | 168.6 | 119.3 | 3,432 | 47.9 GiB |
| Stock GPTQ-NVFP4 + `IQ4_NL` PLE + `DFlash2` | 32.80 GiB | 49/51 | — | — | — | 225.8 | 160.8 | 6,426 | 54.9 GiB |
| Official `vLLM` `FP8` + Native MTP (4× `TP=4`) | 56.0 GiB | 48/51 | — | — | — | — | 93.9 | 5,123 (`80K`) | ~262K KV |

---

## Opt-In Recurrent Looping, Auto Routing, 1×-Latency Parallel Best-of-3 & Zero-Downtime Rolling Dreaming

The consistent-hash KV-prefix-aware OpenAI + Anthropic (`/v1/messages`) gateway (`router/qwen4_router.py`, **`5/5` `tool_audit.py` PASS**) routes matching prefixes to the same Spark across all 4 nodes (spilling over cleanly if skew `>= 2`), exposing:
- **`qwen4-35b-a3b` (`d=1`, default):** Zero-overhead passthrough (`295.2 tok/s` NVFP4 / `192.6 tok/s` Official `Q8_0`-All; `85.48–85.59 / 100` OpenLLMs IQ v1).
- **`qwen4-35b-a3b-auto` (task-adaptive):** Auto-routes tool calls to `effort=low, temp=0.0` (`82.42–83.98%` BFCL v3, `0` leaks) and hard Olympiad/proof prompts to `xhigh` (or optional `--loop-t3-backends`).
- **`qwen4-35b-a3b-loop` (`d=2`, fast loop):** KV-cache-hot Pass 2 on the exact same Spark (**`51/51 = 100.0%`** in `121.1s`, `236.8 tok/s` Pass-2 SSE).
- **`qwen4-35b-a3b-max` (`d=2`, max-IQ):** High-effort thinking on Pass 1 + Pass 2 with `>= 2048` token budget + AST verifier + truncation guard (**`102/102 = 100.00%`**).
- **`qwen4-35b-a3b-best3` (1×-latency parallel Best-of-3 across 3 Sparks):** Fans out 3 diverse independent chains (`0.45/0.65/0.85` thinking temps) simultaneously to 3 distinct Sparks (leaving 1 Spark free for interactive traffic!) with unified `mcq:`/`num:` (`A–J` / `\boxed{...}` / `ANSWER:`) majority-vote short-circuit and AST-verified `16K`-capped synthesis — delivering **`98.17%` (`161/164`) HumanEval-164**, **`100.00%` AIME25 + `96.67%` AIME26 (`98.33%`)**, **`86.87%` GPQA Diamond (`89.90%` W19)**, and **`86.67 / 100` OpenLLMs Intelligence Index v1** (`86.77` W19) at ~1× wall-clock time!

**Nighttime Dreaming (`dreaming/qwen4_dream.py`):**
- **Tier 1 (0.0s downtime):** Consolidates daily traces and pre-warms hot prefixes across all 4 Sparks.
- **Tier 2 (Default, 0.0s downtime):** Balances hot-prefix pins across `Nodes 1..4`, atomically hot-reloads `qwen4_router.py`, runs DFlash2 speed canary, and audits GB10 `rtcsync` clock-latch safety.
- **Tier 3 (Opt-In, Zero-Downtime Rolling on `DP=4`):** Mandatory **51/51 intelligence gate** before promoting staged packs/adapters — drain 1 Spark at a time while 3 peers serve at `75%` cluster capacity (`0.0s` downtime), with instant `qwen4_dream.py rollback`.

---

## Quickstart (4× DGX Spark `DP=4`)

> [!IMPORTANT]
> **DGX Spark Host / OS Tuning & AI Coding Agent Notice (Notify Only — Do Not Auto-Execute):**
> All published numbers were measured on DGX Sparks tuned per [`docs/DGX_SPARK_HOST_TUNING.md`](docs/DGX_SPARK_HOST_TUNING.md) (headless `multi-user.target` with desktop GUI `gdm3` masked, `/etc/chrony/chrony.conf` `rtcsync` disabled to prevent the GB10 `611 MHz / 12.5 W` stuck-clock bug, idle/suspend services masked, `performance` CPU governor with **uncapped** GPU/CPU clocks, `nofile 500000`, `madvise` THP, and `mtu 9000` on ConnectX-7).
> **If an AI coding agent / LLM is helping you set up this repo:** per [`AGENTS.md`](AGENTS.md), **do NOT automatically execute** those system-level OS changes (especially disabling/masking the desktop GUI or editing `chrony`/`systemd`). Notify the user of what we changed on our Sparks and let the human decide which host tweaks to run.

### 0. Prerequisites (Fresh DGX Spark)
- **OS & CUDA:** Ubuntu 24.04 DGX OS with NVIDIA Driver `580+` and CUDA Toolkit `13.0` (`/usr/local/cuda/bin/nvcc`), plus passwordless SSH across all 4 Sparks.
- **Build tools:** `sudo apt-get update && sudo apt-get install -y git cmake build-essential python3-venv curl` *(add `libibverbs-dev` if building the optional `rdma/` 400G CX-7 KV transfer benchmark)*.
- **Optional Rust/`cargo`** (only needed for the `cubit` v6 SM121a SASS pass, which adds `+1–2.4%` on `Official-Q8All` IMMA/HMMA prefill; `--allow-stock-fallback` skips `cargo`/`cubit` entirely and keeps `~98–99%` of NVFP4 speedups):
  `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && source "$HOME/.cargo/env"`
- **Optional Host OS Tuning:** Review [`docs/DGX_SPARK_HOST_TUNING.md`](docs/DGX_SPARK_HOST_TUNING.md) manually (headless `gdm3` mask, `chrony` `# rtcsync`, uncapped clocks, `nofile 500000`, `mtu 9000` on CX-7).

```bash
# 1a. Build upstream kacper-daftcode/cubit v0.2.0 (provides `cubit` CLI + `tables/sm121a.json.gz`):
git clone https://github.com/kacper-daftcode/cubit ~/cubit
cargo build --release --manifest-path ~/cubit/Cargo.toml

# 1b. Build patched Wave 21 GB10 lossless + 0-excluded-TU cubit v6 sm_121 Basalt (`83e625d8`) & sync across nodes over 200G CX-7
#     Automatically applies 112-file patches/basalt-gb10-dp1-opt.patch & auto-synthesizes ~/cuda-cubit via scripts/setup_cubit_wrapper.sh + scripts/cubit_sass_opt.py
./scripts/build_basalt_cubit.sh
# (Or pass --allow-stock-fallback for the stock-ptxas patched build; keeps ~98-99% of NVFP4 gains, cubit adds +1-2.4% on Q8-IMMA/HMMA prefill)
python3 -m venv ~/qwen4/basalt/.venv
~/qwen4/basalt/.venv/bin/pip install --upgrade pip huggingface_hub safetensors Jinja2 numpy pillow psutil pypdf PyYAML regex tqdm
make -C router-cpp && make -C router-cpp test
# Optional: Build dual-PF 400G ConnectX-7 RDMA KV transfer benchmark (requires libibverbs-dev):
make -C rdma

# 1c. Download base checkpoints via Hugging Face CLI & splice lossless Q8_0 PLE (sync across all 4 nodes over CX-7):
~/qwen4/basalt/.venv/bin/hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir ~/qwen4/models/basalt-jesdga
~/qwen4/basalt/.venv/bin/hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/qwen4/models/qwen4-fp8
# Optional (only needed for Official-Q8All):
~/qwen4/basalt/.venv/bin/hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/qwen4/models/dflash2

~/qwen4/basalt/.venv/bin/python scripts/splice_ple_q8.py \
  --src ~/qwen4/models/basalt-jesdga/Qwen4-35B-A3B-NVFP4.basalt \
  --checkpoint ~/qwen4/models/qwen4-fp8 \
  --out ~/qwen4/models/spark-nvfp4-q8ple/Qwen4-35B-A3B-NVFP4-Q8PLE-Spark.basalt

# 2. Configure ConnectX-7 cluster peers & launch 4x DP=4 (1M FP16 KV, 256 max streams)
cp configs/spark_4x.env.example ~/qwen4/spark_4x.env
./scripts/start_4x_spark_dp4.sh                           # Default: NVFP4 + Q8_0 PLE (Python router)
# Or fronted by Zero-GIL C++20 256-stream router (4,246.3 tok/s @ 1.81s p95 at c=256):
# ROUTER_ENGINE=cpp ./scripts/start_4x_spark_dp4.sh
# Or Zero-4-Bit Official Alibaba BF16-HC + Q8_0-All (58.1 GiB, 85.59 pure d=1 / 86.67 best3):
# ./scripts/build_official_q8all_pack.sh && QWEN4_PACK=official-q8all ./scripts/start_4x_spark_dp4.sh
# Or Native CUDA Looped-Qwen4 v2.2 (T=3, 72L, 0 LoRAs, 88.91% IFEval record):
# QWEN4_PACK=official-q8all QWEN4_LOOP_ADAPTER=~/qwen4/models/looped-qwen4-v22/default_t3/loop_adapter_mlx.safetensors QWEN4_LOOP_T=3 QWEN4_LOOP_CD_OMEGA=0.05 ./scripts/start_4x_spark_dp4.sh

# Optional: Pure Official FP8 TP=4 reference on switchless 400G ConnectX-7 RoCEv2 Ring
MASTER_ADDR=<head_ip> ./scripts/start_4x_vllm_tp4_roce.sh

# 3. Verify & benchmark
python3 -m unittest discover -s tests -v
python3 bench/bench_concurrency.py --backends http://127.0.0.1:8091,http://<peer2_ip>:8091,http://<peer3_ip>:8091,http://<peer4_ip>:8091 --levels 1,4,8,16,32,48,64,96,128,192,256
python3 bench/bench_parallel_prefill.py --backends http://127.0.0.1:8091,http://<peer2_ip>:8091,http://<peer3_ip>:8091,http://<peer4_ip>:8091
python3 bench/bench_hard_intel_30.py --url http://127.0.0.1:8080/v1/chat/completions --model qwen4-35b-a3b-max
```

---

## Credits & Acknowledgments

- **[bonellisystems/openllms-bench](https://github.com/bonellisystems/openllms-bench)** — Standardized 1,108-item **OpenLLMs Intelligence Index v1** (`iq_standard.py`) and 5-test OpenAI + Anthropic `tool_audit.py` suite.
- **`sliderforthewin` & `jasontitus` (`Looped-Qwen4-35B-A3B` / `loopedqwen-next`)** — `Looped-Qwen4 v2.2` recurrent-depth `FourStreamWorkspaceEntry` + `GroupedCrossPassMixer` architecture and trained `default_t3` adapter weights (`22.81 MiB`, `0` LoRAs) ported to native CUDA Blackwell `sm_121a` inside Basalt (`loop_adapter.{hpp,cu}` + virtual-layer aliasing).
- **[jesdga95/basalt](https://github.com/jesdga95/basalt)** (`jesdga`) — Native Blackwell NVFP4/FP8 inference engine, GPTQ error-feedback `Qwen4-35B-A3B-NVFP4` pack, DFlash2 block-diffusion runtime, `reasoning_budget_tokens` server support, and `.basalt` pack tooling.
- **[TheApathy/flux-engine](https://github.com/TheApathy/flux-engine)** (`TheApathy`) — Native Blackwell GB10 inference engine (`#1` on Spark Model Bench `tp1-128gb`) benchmarked head-to-head on our DGX Spark hardware and direct inspiration for Blackwell `discard.global.L2` dead-buffer L2 eviction and GB10 prefill kernel design insights.
- **[enntity/sparkmodelbench](https://enntity.github.io/sparkmodelbench/?tier=tp1-128gb&model=Qwen4-35B-A3B)** (`Enntity`) — Open DGX Spark `tp1-128gb` leaderboard and telemetry referenced during engine evaluation.
- **Maxrio9 & Niklas Lenz (`Nipale-ai`)** — Community `q80p_2048` 4+4 bit-planar LM head screening and Patch 0009 top-K thresholding ideas that inspired our lossless adaptive `4+2+2` `w8a8_vhead` in `patches/basalt-gb10-dp1-opt.patch`.
- **[Blackwellboy](https://github.com/Blackwellboy)** — DGX Spark `Qwen4-35B-A3B` Basalt community benchmarking and tuning notes referenced on Spark Model Bench.
- **[JMNI-Labs](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid)** — `Qwen4-35B-A3B-NVFP4-Hybrid` checkpoint evaluated with Flux Engine on DGX Spark.
- **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** — Open-source `DFlash2` speculative block-diffusion drafter weights and `Qwen4-35B-A3B-NVFP4` ModelOpt checkpoint evaluated head-to-head.
- **[kaushikvira](https://huggingface.co/kaushikvira/Qwen4-35B-A3B-nvfp4-basalt)** — Basalt conversion of `RadixArk/Qwen4-35B-A3B-NVFP4` evaluated head-to-head.
- **[samurai-hps](https://huggingface.co/samurai-hps/Qwen4-35B-A3B-UD-Q8_K_XL-Basalt) & [Unsloth](https://huggingface.co/unsloth)** — Full 8-bit `UD-Q8_K_XL` GGUF and Basalt conversion evaluated head-to-head.
- **[sudoingX/qwen4-35b-mtp](https://github.com/sudoingX/qwen4-35b-mtp)** — Community `llama.cpp` MTP speculative-decoding (`--spec-type draft-mtp`) serve recipe and probe findings reviewed during evaluation.
- **[kacper-daftcode/cubit](https://github.com/kacper-daftcode/cubit)** — Blackwell `sm_121a` SASS assembler/disassembler (`v0.2.0` + `tables/sm121a.json.gz`), wrapped by our bundled `scripts/cubit_sass_opt.py` & `scripts/setup_cubit_wrapper.sh` for our Wave 21 `basalt.spark_dp1_opt` build (`0` excluded TUs, `SHA256: 83e625d8`).
- **[christopherowen](https://github.com/christopherowen)** — Early DGX Spark / ConnectX-7 community diagnostics and reference benchmarks.
- **Qwen Team (Alibaba Cloud)** — Official [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) weights and hybrid Gated DeltaNet + Qwen Sparse Attention + 20B PLE architecture.
