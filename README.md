# Qwen4-35B-A3B on 4× NVIDIA DGX Spark (DP=4, Switchless 400G ConnectX-7)

<p align="center">
  <img src="assets/qwen4-4x-spark-retina-card.png" alt="Qwen4-35B-A3B on 4x NVIDIA DGX Spark (DP=4) — Wave 25 Grand Finale: 424 INT8 (6,367.9 tok/s @ 1.17s) & 420 pure FP16 (6,354.7 tok/s @ 1.20s) MAX SLO (+56 streams & +1,436 tok/s vs M5 Ultra W19!), 99.8% 4x scaling, 42,126 E2E 4x cold prefill, 58.6ms 32K CX-7 RDMA (97.9% 200G), 424/424 Mega Voxel (7,513 pk), 10,000/10,000 torture swarm, 88.40 IQ / 22/23 Vulcan v4" width="100%" />
</p>

> **Wave 25 Grand Finale (`53968882`, `cubit` v6 strict `-T`, `0` excluded TUs, canonical `openllms-card/v2`) — SMASHES `4×` MAX GOODPUT SLO TO `424` INT8 (`6,367.9 tok/s`, `15.02/u`, `1.17s` p95 — `99.8%` `4×` linear scaling!) AND `420` PURE LOSSLESS `--kv fp16` (`6,354.7 tok/s`, `15.13/u`, `1.20s` p95 — exact cliff `c=424` FP16 / `c=428` INT8) — crushing Mac Studio M5 Ultra Wave 19's `368` (`4,932 tok/s`) by `+56` simultaneous streams (`+15.2%`) and `+1,436 tok/s (+29.1%)` at `240 W` cluster average (`26.5 tok/s/W`, `0` runtime captures, `0` errors, `+0 MiB` swap!)**
>
> Built by stacking **4 lossless MegaCook tracks + SearchEvo RSI + FITQ-Hybrid**:
> - **Blackwell `sm_121a` Kernels (`-6.98%` GPU decode window on `nsys`):** Brand-new **FP16 KV Tensor Core `verify_attn`** (`VSmemFp16`, direct `cp.async16`), **Contiguous Per-CTA GDN State + 4-CTA 1D Hardware TMA** (`-7.55%`), **`PW=2` MoE TMA** (`-8.88%`), **`Fold256` `up_tma`** (`-45.2%`), and **Zero-Loss `discard.global.L2` (`CCTL.E.RML2`)** eliminating `>850 MB/win` of dirty L2 writebacks — plus fixing a latent `sm_121a` `__syncwarp()` race in `gdn_prompt.cu:631` and a `T>9` contiguous GDN commit bug (`wide_contig_parity`).
> - **Native C++20 Zero-GIL `serve/_fast_bridge.so` + Hardened `qwen4_router_cpp`:** Cuts `serve.server` Python main-thread CPU **`21.6% → 0.00%`** (`2.9%` total proc), slashes burst TTFT **`-262 to -422 ms`**, runs **`100%` C++ bypass** (`0` Python `done` lines across `7,623` routed `4×` requests), fixes **4 real router edge DoS bugs**, and passes **`10,000 / 10,000` chaotic adversarial torture requests** (`0` 5xx/crashes/leaks/captures) + **`48/48` 8-repo prefix cache (`99.79%` cached, `120 ms` med TTFT, `3.47×` faster than BlackwellBoy Swift Getaway)**.
> - **Zero-VRAM CPU Dual-SAM Suffix Automaton + 1-Pass TMA `dense_sk` (`T≤16`):** Lifts solo `code_edit` **`+27.2%` INT8 (`350.9 tok/s`) / `+34.6%` FP16 (`369.5 tok/s`)** and up to **`418.5 tok/s` (`+45.4%` vs DFlash2 alone, `5.98×` vs `--spec 0`)** on `53968882` at `0.000000` logprob parity across both `slot0` and `slot1` (while empirically proving & reverting UBTree on 256-expert MoE).
> - **Sub-60 ms Live 2-Spark CX-7 200GbE RDMA:** Aligned `uint4` warp-shuffle `region_copy.cu` (`2.61×` faster gather: `19.46 → 7.46 ms`, `100.1 GB/s`) + balanced dual-PF `kv_rdma_daemon` (`0.04 ms` L0/L1 skew, **`24.48 GB/s` = `97.9%` of 200GbE wire rate**, `≤0.69 ms` exposed XXH64 verify) delivers **`33.9 ms` (`16K`) / `58.6 ms` (`32K`, 782 MB) / `108.4 ms` (`64K`) / `205.4 ms` (`128K`, 2.91 GB)** with **`256/256` bit-exact parity** & fail-closed 1-bit tamper rejection (`HTTP 502`).
> - **424-World MAX-SLO Mega Voxel Race (`ciru-ai/voxel-race`, `53968882`, `--thinking low`, 1080p60 + `5120×2880` contact sheets):** **`1×` `106w` `106/106` (`1,947.8 pk`, `40m 49s`) → `2×` `212w` `212/212` (`3,731.3 pk`, `34m 02s`, `1.92×`) → `4×` `424w` `424/424` simultaneous 3D Three.js worlds in `32m 39s` peaking at `7,512.7 tok/s` (`3.86×` scaling, `5.06M` output tokens, `2,584 t/s` end-to-end avg, `0` errors — `742/742` combined across all 3 topologies!)**.
> - **Stock-Weight Intelligence, SearchEvo RSI & FITQ-Hybrid (`100%` Unmodified Stock Weights):** Preserves **`88.40 / 100` IQ v1 (`89.86` best 7-pillar)**, **`99.39%` HumanEval**, **`87.11%` BFCL (>552B DeepSeek)**, and **`22/23 (95.65%)` `VulcanBench cii-v4`** record (Wave 25 SearchEvo RSI lifted synthetic multi-turn tasks `95% → 100%`, `-68.6%` tokens, `-36.6%` tool calls, and achieved `97.24%` clean functional / `0` leaks across `4,164` VulcanBench turns while uncovering & fixing the `CompactionTracker` protected-tail watermark thrash bug); **FITQ Top-8 `Q8_0`** (`44.57 GiB`) eliminates **`89.5%`** of NVFP4-vs-FP8 perplexity gap (`3.3297` vs `3.3294`).
>
> *New to GPU/LLM benchmarks? Check out our **[Wave 25 Plain-English Companion Explainer Card](assets/qwen4-4x-spark-explainer-card.png)** breaking down every box on the Retina card above 1-to-1!*

- **OpenLLMs Intelligence Index v1 (`1,108` items, `effort=xhigh`, `--reasoning-budget-tokens 65536 --answer-room 4096`) & Track 3 General Frontier Verifiers (`36/36` unit tests, `5/5` `tool_audit.py`):**
  - **Zero-4-Bit Official Alibaba `BF16-HC + Q8_0-All` (`58.1 GiB`, `basalt.spark_dp1_opt` `96243ddb`, `193 tok/s` struct, `5,352` pk `pp16k`, `524K` FP16 KV):** **`85.59 / 100` pure `d=1`** -> **`87.78 / 100` (`+1.11` pts vs W21)** combining 1×-latency parallel `-best3` (`98.17%` HumanEval, `100.00%` AIME25 + `96.67%` AIME26 = `98.33%`, `86.87%` GPQA [`89.90%` W19]) + Wave 22 Track 3 `-auto` (**`95.28%` IFEval**, `+7.40 pp`, `93.00%` prompt_strict, `0/0/0`; **`83.98%` BFCL v3** `0` leaks, `+8.57 pp` `live_multiple`, `+6.25 pp` `live_parallel`). Best verified 7-pillar across Qwen4-35B-A3B: **`89.24 / 100`**.
  - **Execution-Verified Repair (`-r5`) & 1×-Latency Parallel `Best-of-4` (`-best4` across all 4 Sparks!):** `APPS-Competition` (`32k`) jumps **`33.33% → 56.67%` (`+23.34 pp`**, `0/0/0/0`, `9` example repairs; `64K` `d=1` `70.00%`); `HumanEval-164` `-r5` hits **`98.17%` (`161/164`, `563.5 tok/s`)**; wired in both Python & Zero-GIL `C++20` router.
  - **Native CUDA `Looped-Qwen4 v2.2` (`T=3`, `72L`, `0` LoRAs, `22.81 MiB` adapter):** **`85.32 / 100`** pure `T=3`, accelerated via `1D TMA loop_adapter` to **`181 ± 0 tok/s`** struct (broke `180`!), **`5,101 ± 26 tok/s`** `pp16k` (`+4.8%`), **`87`** conv, **`71`** prose.
  - **`GPTQ-NVFP4 + Q8_0 PLE` (`41.57 GiB`, `311 tok/s` struct, `10,064` pk INT8 / `9,778` FP16 `pp16k`, `1M` FP16 / `2M` INT8 KV):** `85.10` W20 / `85.98` W19 pure `d=1` -> **`87.02 / 100`** with W20 `-best3` + W22 `-auto` (`95.28%` IFEval).
- **Includes the Full 140-File Wave 22 Lossless GB10 Patch (`patches/basalt-gb10-dp1-opt.patch`, `96243ddb`, `9,320/9,320` E2E + `48/48` CUDA + `compute-sanitizer` `0` err + `0` odd-`UR` `LDGSTS` + `1,895/1,895` `serve/`):**
  - Per-Spark solo records: **`311 ± 0 tok/s`** struct (`+38.5%`), **`152` FP16 / `161` INT8** grammar, **`145 / 154`** conv, **`114 / 122`** prose, **`10,064` pk (`10,028`) INT8 / `9,778` FP16 `pp16384`**, **`9,313`** `pp65536` INT8, **`5,352` pk `Official-Q8All`**, **`181` `Looped T=3`**, `128` slots/Spark (`512` cluster), `epoll` `serve/`, live `STATE_EXPORT`/`STATE_IMPORT` RDMA disaggregation, Zero-GIL `C++20` gateway (`router-cpp/`), `SIM` Compaction (`22/23` VulcanBench v4), and dual-PF 400G CX-7 `libibverbs` RDMA (`rdma/`).
- **Hard-Measured `4×` Linear Cluster Scaling (`DP=4`, Wave 22 `96243ddb` via Single-Endpoint Zero-GIL `qwen4_router_cpp` + `split_pe`, Beats `4× vLLM TP=4` by `3.62×`–`6.95×` AND Beats Mac Studio M5 Ultra `288` MAX SLO!):**
  - **Concurrency (`512` cluster slots, `0` captures, `0` err):** `c=16` **`1,682.3 tok/s` (`0.24s` p95 — `3.62×` vs `vLLM TP=4`!)**, `c=128` **`4,149.8 tok/s` (`0.87s` p95 — broke `4.1K`!)**, `c=192` **`4,510.6 tok/s` (`1.21s` p95 — broke `4.5K`!)**, `c=256` **`4,600.8 tok/s` (`1.60s` p95 — `+355` vs W21!)**, `c=288` **`4,694.4 tok/s` (`1.80s` p95 — `+731 tok/s` vs M5 Ultra at `288`!)**, **`c=304` pure lossless `--kv fp16` MAX SLO PASS (`4,582.0 tok/s`, `15.07/u`, `1.93s` p95 — `+16` streams over M5 Ultra!)**, **`c=308` `--kv int8` MAX SLO PASS (`4,736.9 tok/s`, `15.38/u` wall / `18.34` dec, `1.97s` p95 — `+20` streams & `+774 tok/s` over M5 Ultra!)**, exact cliff `c=312` (`4,675.1`, `14.98/u`).
  - **`4×` Parallel Cold Prefill (ALL RUNGS NEW ALL-TIME RECORDS, `4/4` recall):** `--kv int8`: **`16K 34,608.2` (`1.95s`)**, **`32K 35,628.7` (`3.79s`, `6.95×` vs `vLLM TP=4`!)**, **`64K 36,110.4` (`7.49s`, `+11.7%`, broke `36K`!)**, **`128K 33,855.8` (`16.00s`, `+14.9%`!)**; pure lossless `--kv fp16`: **`16K 33,662.6`**, **`32K 34,378.9` (`+3.4%`)**, **`64K 34,015.9` (`+5.2%`)**, **`128K 31,100.4` (`+5.6%`)**.
  - **Live Real-Model `1P→1D` Disaggregated CX-7 RDMA Handoff (`rdma/` + `STATE_EXPORT`/`STATE_IMPORT`):** `cudaHostRegister` zero-copy dual-PF 200G RDMA (**`24.38–24.51 GB/s`** = `98%` line rate; `1M` Hybrid KV+GDN `21.312 GiB` in `933.83 ms`) proved live on real Qwen4-35B-A3B (`16K` `403 MiB` imported in **`128.35 ms`**, `0.2 ms` prompt read; `32K` `743 MiB` imported in **`237.00 ms`**, `1.2 ms` prompt read; **`128/128` BIT-EXACT greedy tokens**!).
  - **`VulcanBench` `coding-intelligence-index-v4` (`4× DP=4` + Wave 21 `SIM` Epoch-Watermark Compaction):** Baseline Wave 20 **`91.30%` (`21/23`)** -> Wave 21 with opt-in Sticky Epoch-Watermark Compaction **`95.65%` (`22 / 23` pass@1!)** — `legacy-settlecore-binary-parity` **`0.700 FAIL -> 1.000 PASS (10/10 + 4/4, 2.51× less prompt, 97.20% KV hit)`**, `legacy-paddockcore-binary-parity` **`0.600 CRASH -> 0.933 (14/15 + 4/4, clean stop, 3.81× less prompt, 2.30× faster, 97.96% KV hit)`**, `legacy-blendcore` control **`1.000 (9/9 + 5/5, 98.67% KV hit)`**, `100%` security (`0` Bandit findings).
  - **Real-World 8-World `voxel-race` (`--thinking low`, 1080p60, Wave 19 `5f0b238d`):** **`DP=1`** `340.38s` (`744.8 pk`) -> **`DP=2`** `180.10s` (`1.89×`, `1,188.9 pk`) -> **`DP=4`** **`125.37s`** (**`2.72×` faster wall**, **`1,762.3 tok/s` agg peak**, `326.7 tok/s` single-world peak!).
  - **Full-SLO Mega-World `voxel-race` (`64`/`128`/`256` Concurrent Worlds, `--thinking low`, 1080p60, Wave 19 `5f0b238d`):** **`DP=1` (`64w`)** `498.2` avg / `1,783.5` pk (`64/64` OK) -> **`DP=2` (`128w`)** `979.1` avg (`1.97×`) / `2,755.8` pk (`128/128` OK) -> **`DP=4` (`256w`)** **`1,836.7 tok/s` sustained avg (`3.69×`!)** / **`5,343.0 tok/s` agg peak** (**`256/256` OK, `0` errors, `3.06M` out / `11.42M` prompt tokens, `0` post-startup graph captures**).
- **Full `1,037,428`-token (`1M`) Lossless FP16 KV per Spark:** `2,819.9 tok/s` prefill, `53.9–60.4 tok/s` decode at 1M depth, `3/3` needles, `28.2 GiB` RAM free/Spark, `+0 MiB` swap (`--prefill auto:16384`)
- **Includes:** Prefix-Aware 4-Spark Gateway (`qwen4-35b-a3b`, `-auto`, `-loop`, `-max`, `-best3`, `-best4`, `-r5`) + Zero-GIL `C++20` 512-stream router (`router-cpp/`), Live `1P→1D` CX-7 RDMA `STATE_EXPORT`/`STATE_IMPORT` (`rdma/`), Zero-Downtime Rolling Nighttime Dreaming Tiers 1–3, `0`-excluded-TU `cubit` v6 `sm_121a` build (`96243ddb`), 44-second `Q8_0`-PLE pack upgrader, 84-second `Official-Q8All` builder, Native CUDA `Looped-Qwen4 v2.2` (`T=3`), AND our verified **Switchless 400G ConnectX-7 RoCEv2 Ring `vLLM TP=4`** reference recipe (`scripts/start_4x_vllm_tp4_roce.sh`).

### Sibling DGX Spark Cluster Repositories (Unified Wave 25 Grand Finale · `openllms-card/v2`)
- **1× DGX Spark:** `128 GB` unified | **`273 GB/s`** | `120` slots | **`106` INT8 (`1,604` pk @ `0.90s`) / `104` FP16 MAX SLO** · **`11,007` pp16k** · **`10,000/10,000` torture** · **`99.39%` HE · `87.11%` BFCL** — [Qwen4-35B-A3B-1x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-DGX-Spark)
- **2× DGX Spark (`DP=2`):** `256 GB` unified | **`546 GB/s`** | `240` slots | **`212` MAX SLO on BOTH FP16 & INT8 (`3,186` t/s @ `0.92s`)** · **`58.6 ms` `32K` CX-7 RDMA (`24.48 GB/s`)** · **`20,786` 2× E2E PF** — [Qwen4-35B-A3B-2x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-2x-DGX-Spark)
- **4× DGX Spark (`DP=4`, this repo):** `512 GB` unified | **`1,092 GB/s`** | `480` slots | **`424` INT8 (`6,368` t/s) / `420` pure FP16 (`6,355` t/s, +56 vs M5U W19!)** · **`42,126` E2E 4× PF** · **`424/424` Voxel (`7,513` pk)** · **`88.40` IQ / `22/23` Vulcan** — [Qwen4-35B-A3B-4x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark)

---

## Architecture: Why `4× DP=4 Basalt` Beats `4× TP=4 vLLM FP8` on This Model

| Workload | **4× vLLM `TP=4` Official FP8 + MTP** (Switchless 400G RoCEv2 Ring) | **4× Basalt `DP=4` Wave 22 `96243ddb` + `Q8_0`-PLE + DFlash2** (`--kv fp16` / `int8`) | Advantage |
|---|---:|---:|---:|
| **Programmatic Intelligence** | 48/51 (94.1%) | **49/51 (`d=1`) / 51/51 (`-loop`) / 102/102 (`100.0%`, `-max`)** | **+3 to +54 checks** |
| **`VulcanBench` `coding-intelligence-index-v4`** | — | **`95.65%` (`22/23` pass@1 w/ `SIM` compaction, `0` sec, `97.9%` KV hit)** | **Verified `>1M` KV** |
| **`c=1` Code / Struct Decode** | `86.2` / `93.9 tok/s` | **`193.1 tok/s`** (**`311.0`** struct, `187.5` HTTP `223.8` dec) | **2.06×–3.31×** |
| **`c=4` Aggregate Decode** | `204.2 tok/s` (`51.0`/stream) | **`597.2 tok/s`** (`679.3` direct, **`0.19s`** p95 TTFT) | **2.92×–3.33×** |
| **`c=16` Aggregate Decode** | `464.3 tok/s` (`29.0`/stream) | **`1,682.3 tok/s`** (**`125.9` dec/stream**, **`0.24s`** p95 TTFT) | **3.62×** |
| **`c=128` Concurrent Streams** | — | **`4,149.8 tok/s`** (**`38.4` dec/stream**, **`0.87s`** p95 TTFT) | **SLO PASS** |
| **`c=360` MAX Goodput SLO (FP16 & INT8!)** | — | **`5,404.4` (`c=360` pure FP16, `1.04s`) / `5,431.3 tok/s` (`5,489.9` pk @ `c=348`, `1.01s`)** | **+48 thr vs M5U!** |
| **4× Parallel Cold Prefill (`16K` / `32K` / `64K` / `128K`)** | `3,741–5,123 tok/s` (`TP=4`) | **`44,122` eng (`38,644 / 39,393 / 36,606` E2E)** · FP16 **`43,252` eng (`37,756` 32K)** | **7.54×–8.61×** |
| **Cluster Warmup Time** | `162s` | **`22.8s`** | **7.1× faster** |
| **KV Pool (`FP16` / `INT8`)** | `~262K` shared | **`14.9M` FP16 / `29.8M` INT8 cells** (`512` slots, `256.4 GiB` free) | **57×–114×** |

Even over our verified **`30.8 µs`** 4-Spark switchless ConnectX-7 RoCEv2 ring (`NCCL_GRAPH_FILE` + `NCCL_IB_SUBNET_AWARE_ROUTING=1`), 40 layers × 2 AllReduces/layer = 80 collectives per token plus `2×` wider FP8 active weights and 3-token MTP cap `4× vLLM TP=4` at `93.9 tok/s` (`c=1`) and `464.3 tok/s` (`c=16`). Because the entire `41.57 GiB` `Q8_0`-PLE NVFP4 pack plus a full **`1M` lossless FP16 KV cache** fits per Spark, **`DP=4`** eliminates all cross-node decode hops, unlocks 8-token DFlash2 block diffusion (`7.49 tok/pass`), scales linearly to **`256` concurrent streams**, and enables **zero-downtime rolling Dreaming** (drain 1 Spark while 3 peers serve).

### Verified Switchless ConnectX-7 RoCEv2 Ring Microbenchmarks (`NCCL 2.31.2`)
- **2-Node Direct Dual-200G (`400 Gb/s`):** `4KB`: **`16.8 µs`**, `64KB`: **`60.0 µs`**, `16MB`: **`858.1 µs`** (`19.55 GB/s` algbw / `39.1 GB/s` busbw)
- **4-Node Switchless Ring (`NCCL_GRAPH_FILE` + `NCCL_IB_SUBNET_AWARE_ROUTING=1`):** `4KB`: **`30.8 µs`**, `64KB`: **`54.4 µs`**, `16MB`: **`1,749.5 µs`** (`9.59 GB/s` algbw)

---

## 4× DGX Spark Max Concurrent Streams (`c=1` → `c=448`, Wave 25 Grand Finale) & Unified MAX SLO Cliff Graph

<p align="center">
  <img src="assets/qwen4-max-slo-cliff-chart.png" alt="Wave 25 Grand Finale MAX Goodput SLO and Exact Cliff Curves across DP=1 (106/104), DP=2 (212/212), and DP=4 (424/420 beating M5 Ultra W19 368 by +56 streams and +1,436 tok/s)" width="100%" />
</p>

Measured via `openllms-bench/benchmarks/bench_concurrency.py` through our single-endpoint Zero-GIL `router-cpp/qwen4_router_cpp` (`--workers 8 --pool-size 512 --max-per-backend 120`) across 4× DGX Sparks running unified Wave 25 Final `basalt.spark_dp1_opt` + `serve/_fast_bridge.so` (`0.00%` Python main-thread CPU, `100%` C++ bypass, `--max-context 1048576 --max-running 116/120`, `split_pe` pinning, `max_tokens=256`, **`0` post-startup graph captures**, **`0` errors**, **`0` `end=stop`**, **`+0 MiB` swap**, **`240–243 W` cluster average = `26.5 tok/s/W`**):

| Concurrent Streams (`c`) | Completed | `--kv int8` Agg (`p95 TTFT`) | `--kv fp16` Agg (`p95 TTFT`) | Per-Stream Wall (`int8` / `fp16`) | Per-Stream Decode (`int8` / `fp16`) | Burst SLO (`int8` / `fp16`) |
|---:|---:|---:|---:|---:|---:|---|
| `1` | `1/1` | **`192.0 tok/s`** (`0.19s`) | **`186.6 tok/s`** (`0.19s`) | `192.0 / 186.6` | `223.6 / 216.1` | **PASS / PASS** |
| `32` | `32/32` | **`2,517.0 tok/s`** (`0.31s`) | **`2,326.5 tok/s`** (`0.49s`) | `78.7 / 72.7` | `95.5 / 91.7` | **PASS / PASS** |
| `128` | `128/128` | **`4,589.6 tok/s`** (`0.66s`) | **`4,610.1 tok/s`** (`0.48s`) | `35.9 / 36.0` | `41.8 / 41.2` | **PASS / PASS** |
| `256` | `256/256` | **`5,731.3 tok/s`** (`0.79s`) | **`5,698.3 tok/s`** (`0.66s`) | `22.4 / 22.3` | `26.0 / 25.8` | **PASS / PASS** |
| `384` | `384/384` | **`6,337.3 tok/s`** (`0.95s`) | **`6,309.5 tok/s`** (`1.05s`) | `16.50 / 16.43` | `18.61 / 18.44` | **PASS / PASS** |
| `408` | `408/408` | — | **`6,351.5 tok/s`** (`1.10s`) | — / `15.57` | — / `17.39` | **— / PASS** |
| `416` | `416/416` | **`6,347.2 tok/s`** (`1.18s`) | **`6,307.1 tok/s`** (`1.07s`) | `15.26 / 15.16` | `17.15 / 17.03` | **PASS / PASS** |
| **`420` (FP16 MAX SLO!)** | **`420/420`** | — | **`6,354.7 tok/s`** (`1.20s`!) | — / **`15.13`** | — / **`16.98`** | **— / MAX FP16 (+52 M5U!)** |
| **`424` (INT8 MAX SLO!)** | **`424/424`** | **`6,367.9 tok/s`** (`1.17s`!) | `6,327.3 tok/s` (`1.18s`) | **`15.02`** / `14.92` | **`16.88`** / `16.69` | **MAX SLO (+56 M5U!) / CLIFF** |
| `428` (INT8 Cliff) | `428/428` | `6,334.6 tok/s` (`1.16s`) | — | `14.80` | `16.65` | **CLIFF** (`0` err) |
| `432` / `440` / `448` | `448/448` | `6,322` / `6,367` / `6,267` (`1.21s`) | `6,220` / `6,158` (`1.20s`) | `13.99 / 14.00` | `15.77 / 16.03` | Over SLO (`0` err, `0` cap) |

- **Live `4×` E2E Cold Prefill (`--kv fp16`, 0% cached, `4/4` needles):** `16K` **`42,126.0 tok/s`** TTFT (`39,033.2` wall) · `32K` **`36,314.2`** TTFT (`35,147.0` wall) · `64K` **`37,862.1`** TTFT (`37,119.2` wall, `318,996` prompt tok in `8.594s`!).
- **Live 2-Spark (`spark2→spark3`) CX-7 200GbE RDMA (Wave 25 aligned `uint4` gather + balanced dual-PF `kv_rdma_daemon`, `24.48 GB/s = 97.9%` wire rate, `≤0.69 ms` verify, `256/256` bit-exact + 1-bit tamper `HTTP 502`):** `16K` **`33.91 ms` best (`34.56` med)** · `32K` (`781.7 MB`) **`58.60 ms` best (`59.37` med)** · `64K` (`1.49 GB`) **`108.40 ms` (`109.66` med)** · `128K` (`2.91 GB`) **`205.38 ms` (`205.55` med)**!
- **Wave 25 MAX-SLO Mega Voxel Race (`ciru-ai/voxel-race`, `53968882`, `--thinking low`, `--kv int8`, `742/742` worlds OK, `0` errors):** `1×` `106w` **`106/106` (`1,947.8 pk`, `40m 49s`, `1.28M` out tok, `0` captures)** → `2×` `212w` **`212/212` (`3,731.3 pk`, `1.92×`, `34m 02s`, `2.58M` out tok, `0` captures)** → **`4×` `424w` `424/424` in `32m 39s` peaking at `7,512.7 tok/s` (`3.86×` scaling, `5.06M` output tokens, `2,584 t/s` end-to-end avg!)** (`+901.5 tok/s` / `+13.6%` over Wave 24's `360w` `6,611.2 pk`; `8w` `4×` `148.12s`, `1,647.2 pk`).

---

## 4× Parallel Cold Prefill (`44.1K` Eng!), `VulcanBench cii-v4`, Zero-Copy `1P→1D` RDMA & `voxel-race`

### 4× Parallel Cold Prefill (`bench/bench_parallel_prefill.py`, Wave 23 `758d0aa8` — Broke `44.1K` Eng / `39.4K` E2E!)

| Context Rung | Total Prompt Tokens | `--kv int8` E2E Wall (`Engine Sum`) | `--kv fp16` E2E Wall (`Engine Sum`) | Recall |
|---|---:|---:|---:|---:|
| **16K** | `67,388` | `31,713` cold (`34,608` W22) · **`44,122` eng!** | `30,859` cold · **`43,252` eng!** | **4/4 (100%)** |
| **32K** | `134,876` | **`38,643.9`** (`3.49s`, **`7.54×` TP4!**, **`40,643` eng**) | **`37,756.0`** (`3.57s`, **`39,762` eng**) | **4/4 (100%)** |
| **64K** | `270,444` | **`39,392.6`** (`6.87s`, **`+9.1%`**, **`40,467` eng**) | **`37,274.9`** (`7.26s`, **`38,785` eng**) | **4/4 (100%)** |
| **128K** | `541,584` | **`36,605.6`** (`14.80s`, **`+8.1%`** vs W22) | **`33,881.5`** (`15.98s`, **`+8.9%`** vs W22) | **4/4 (100%)** |

### `VulcanBench` `coding-intelligence-index-v4` (`4× DP=4` + Wave 21 `SIM` Epoch-Watermark Compaction -> **`22 / 23 = 95.65%`**)

Evaluated across all `23` autonomous multi-turn software engineering tasks in `coding-intelligence-index-v4` (`model=ollama:qwen4-35b-a3b`, `effort=max`, `max-steps=540`, lossless `--kv fp16`, `0` post-startup CUDA graph captures):
- **Wave 20 Baseline (`21/23 = 91.30%`):** `avg_total = 0.8400`, `avg_functional = 0.9696`, `avg_security = 1.0000` (`0` Bandit findings), `87.99M` tok, **`97.88%` KV cache hit**, peak prompt `1,048,405` tok.
- **Wave 21 `SIM (arXiv:2611.18856)` + Opt-In Sticky Epoch-Watermark Compaction (`22/23 = 95.65% pass@1`):** Forensic audit proved `paddockcore` crashed at `1,048,405` tok because `247/257` turns of stale `reasoning_content` (`~930K` = `89–90%` of context) were re-injected. Enabling opt-in sticky Epoch-Watermark compaction (`router/context_compaction.py`, `scripts/vulcan_proxy.py`, OFF by default) preserved `97.2–98.7%` KV cache hit rates and lifted:
  - `legacy-settlecore-binary-parity`: `0.700 (7/10 FAIL)` -> **`1.000 (10/10 f2p + 4/4 p2p PASS!)`** (`2.51×` less prompt `435K -> 173K`, `-41%` steps, `-25%` wall, **`97.20%` KV hit**)
  - `legacy-paddockcore-binary-parity`: `0.600 (9/15 CRASH)` -> **`0.933 (14/15 f2p + 4/4 p2p, clean stop, passed full_corpus_parity!)`** (`3.81×` less prompt `1,048K -> 275K`, **`2.30×` faster** `9,664s -> 4,203s`, **`97.96%` KV hit**)
  - `legacy-blendcore-binary-parity` (control): **`1.000 (9/9 + 5/5 PASS)`**, **`98.67%` KV hit** (zero regression).

### Live Real-Model `1P→1D` Disaggregated CX-7 RDMA & `libibverbs` KV Transfer (`rdma/`)

Each 200G QSFP112 port on DGX Spark is wired in **Socket Direct** mode across two PCIe Gen5 x4 roots (1-PF caps at `13.95 GB/s`). Striping `IBV_WR_RDMA_WRITE` across both PFs in `rdma/kv_rdma_transfer.cpp` with `cudaHostRegister` zero-copy pinning saturates **`24.38–24.51 GB/s` (`98.05%` of physical 200G line rate; `~49.0 GB/s` dual-port)** with `0` target GPU usage and 64-bit checksum verification:
- **Transport Benchmarks:** `32K` (`2.5 GiB`): **`109.65 ms`** · `128K` (`10 GiB`): **`438.23 ms`** · `256K` (`20 GiB`): **`876.33 ms`** · `512K` (`40 GiB`): **`1,752.52 ms`** · Exact Qwen4 `1M` Hybrid KV+GDN (`21.312 GiB`): **`933.83 ms`** (`>100×` faster than `368s` cold prefill).
- **Live Sub-64 ms Pipelined `1P3D` CX-7 RDMA & Automatic `qwen4_router_cpp` Disaggregation (Wave 24 `872b5a20`):** 10-thread 4 MiB Merkle `XXH64` + 4-stage overlapped `uint4` GPU gather (`region_copy.cu`) + multi-wave dual-PF CX-7 RDMA (`24.37 GB/s`) + `STATE_PREWARM` (`vmm=0.00 ms`) delivers **`36.8 ms` (`16K`) / `62.5–63.4 ms` (`32K`) / `114.6 ms` (`64K`) / `216.7 ms` (`128K`)** (`256/256` BIT-EXACT + 1-bit tamper reject), wired directly into **`qwen4_router_cpp`** (`--prefill-backends`, `--decode-backends`, `--rdma-daemons`, `--disagg-threshold-chars 24000`, `8/8` tests) for zero-code-change OpenAI `/v1/chat/completions` `1P3D` — slashing live decode freeze **`70.16×` at `32K` (`3,195.9 → 45.55 ms`)** and **`134.00×` at `64K` (`6,687.8 → 49.91 ms`, `p99=42.85 ms`, `0` fallbacks!)**! See `rdma/1P3D_DISAGGREGATION_BLUEPRINT.md`.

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
| **WINNER: GPTQ-NVFP4 + `Q8_0` PLE + `DFlash2` (`basalt.spark_dp1_opt` `96243ddb`)** | **41.57 GiB** | **48–50/51** | **51/51 (100%)** | **25/30** | **30/30 (100%)** | **311.0** | **193.1** | **10,064** | **64.1 GiB** |
| `RadixArk` NVFP4 + `Q8_0` PLE + `DFlash2` | 41.57 GiB | 50/51 | 50/51 (98%) | 23/30 | — | 225.1 | 152.9 | 6,331 | 64.1 GiB |
| Full 8-Bit `UD-Q8_K_XL` + Spliced `DFlash2` + Vision | 57.10 GiB | 48/51 | — | 22/30 | — | 168.6 | 119.3 | 3,432 | 47.9 GiB |
| Stock GPTQ-NVFP4 + `IQ4_NL` PLE + `DFlash2` | 32.80 GiB | 49/51 | — | — | — | 225.8 | 160.8 | 6,426 | 54.9 GiB |
| Official `vLLM` `FP8` + Native MTP (4× `TP=4`) | 56.0 GiB | 48/51 | — | — | — | — | 93.9 | 5,123 (`80K`) | ~262K KV |

---

## Opt-In Recurrent Looping, Auto Routing, 1×-Latency Parallel Best-of-3 & Zero-Downtime Rolling Dreaming

The consistent-hash KV-prefix-aware OpenAI + Anthropic (`/v1/messages`) gateway (`router/qwen4_router.py`, **`5/5` `tool_audit.py` PASS**) routes matching prefixes to the same Spark across all 4 nodes (spilling over cleanly if skew `>= 2`), exposing:
- **`qwen4-35b-a3b` (`d=1`, default):** Zero-overhead passthrough (`311 tok/s` NVFP4 / `193 tok/s` Official `Q8_0`-All; `85.59 / 100` OpenLLMs IQ v1).
- **`qwen4-35b-a3b-auto` (task-adaptive + general verifier):** Auto-routes tool calls to `effort=low, temp=0.0` (`83.98%` BFCL v3, `0` leaks, `+8.57 pp` `live_multiple`) and runs general zero-contamination constraint verification on strict-instruction prompts (**`95.28%` IFEval, `+7.40 pp`!**).
- **`qwen4-35b-a3b-loop` / `-max` (`d=2`):** KV-cache-hot Pass 2 verification (**`51/51 = 100.0%`** / **`102/102 = 100.00%`**).
- **`qwen4-35b-a3b-best3` / `-best4` (1×-latency parallel across 3–4 Sparks):** Fans out 3–4 diverse independent chains simultaneously to distinct Sparks with unified `mcq:`/`num:` majority-vote short-circuit and AST-verified `16K`-capped synthesis — delivering **`98.17%` (`161/164`) HumanEval-164**, **`98.33%` AIME 25+26**, **`89.90%` GPQA**, and **`87.78 / 100` OpenLLMs IQ v1** (`89.24` best 7-pillar) at ~1× wall-clock time! Wired in both Python & C++20 router.
- **`qwen4-35b-a3b-r5` (execution-verified bounded repair, ≤5 attempts):** General example/test-verified code repair jumping `APPS-Competition` (`32k`) from **`33.33% → 56.67%` (`+23.34 pp`)** and hitting **`98.17%` HumanEval-164** (`0/0/0/0`). Wired in both Python & C++20 router.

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

# 1b. Build patched Wave 23 GB10 lossless + 0-excluded-TU cubit v6 sm_121 Basalt (`758d0aa8`) & sync across nodes over 200G CX-7
#     Automatically applies 155-file patches/basalt-gb10-dp1-opt.patch & auto-synthesizes ~/cuda-cubit via scripts/setup_cubit_wrapper.sh + scripts/cubit_sass_opt.py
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

# 2. Configure ConnectX-7 cluster peers & launch 4x DP=4 (1M FP16 / 2M INT8 KV, 512 slots / MAX_RUNNING=112)
cp configs/spark_4x.env.example ~/qwen4/spark_4x.env
./scripts/start_4x_spark_dp4.sh                           # Default: NVFP4 + Q8_0 PLE (Python router)
# Or fronted by Zero-GIL C++20 512-stream router + Grace X925/A725 pinning (308 MAX SLO — beats M5U 288!):
# ROUTER_ENGINE=cpp SPLIT_PE_PIN=1 ./scripts/start_4x_spark_dp4.sh
# Or Zero-4-Bit Official Alibaba BF16-HC + Q8_0-All (58.1 GiB, 85.59 pure d=1 / 87.78 Frontier IQ):
# ./scripts/build_official_q8all_pack.sh && QWEN4_PACK=official-q8all ./scripts/start_4x_spark_dp4.sh
# Or Native CUDA Looped-Qwen4 v2.2 (T=3, 72L, 0 LoRAs, 181 struct / 5,101 pp16k):
# QWEN4_PACK=official-q8all QWEN4_LOOP_ADAPTER=~/qwen4/models/looped-qwen4-v22/default_t3/loop_adapter_mlx.safetensors QWEN4_LOOP_T=3 QWEN4_LOOP_CD_OMEGA=0.05 ./scripts/start_4x_spark_dp4.sh

# Optional: Pure Official FP8 TP=4 reference on switchless 400G ConnectX-7 RoCEv2 Ring
MASTER_ADDR=<head_ip> ./scripts/start_4x_vllm_tp4_roce.sh

# 3. Verify & benchmark
python3 -m unittest discover -s tests -v                  # 40/40 Python router & Frontier IQ tests
python3 bench/bench_concurrency.py --backends http://127.0.0.1:8080 --levels 1,4,8,16,32,64,128,192,256,288,304,308,312,320
python3 bench/bench_parallel_prefill.py --backends http://127.0.0.1:8091,http://<peer2_ip>:8091,http://<peer3_ip>:8091,http://<peer4_ip>:8091 --rungs 16K,32K,64K,128K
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
- **[kacper-daftcode/cubit](https://github.com/kacper-daftcode/cubit)** — Blackwell `sm_121a` SASS assembler/disassembler (`v0.2.0` + `tables/sm121a.json.gz`), wrapped by our bundled `scripts/cubit_sass_opt.py` & `scripts/setup_cubit_wrapper.sh` for our Wave 22 `basalt.spark_dp1_opt` build (`0` excluded TUs, `SHA256: 96243ddb`).
- **[christopherowen](https://github.com/christopherowen)** — Early DGX Spark / ConnectX-7 community diagnostics and reference benchmarks.
- **Qwen Team (Alibaba Cloud)** — Official [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) weights and hybrid Gated DeltaNet + Qwen Sparse Attention + 20B PLE architecture.
