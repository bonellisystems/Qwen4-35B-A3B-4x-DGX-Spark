# Qwen4-35B-A3B on 4× NVIDIA DGX Spark (DP=4, Switchless 400G ConnectX-7)

<p align="center">
  <img src="assets/qwen4-4x-spark-retina-card.png" alt="Qwen4-35B-A3B on 4x NVIDIA DGX Spark (DP=4) — 91.30% (21/23) VulcanBench cii-v4, 86.67/100 OpenLLMs Intelligence Index v1, 256 streams (4,216.8 tok/s SLO PASS), 32,542.9 tok/s 4x 32K prefill, 97.88% KV hit @ 1.05M ctx" width="100%" />
</p>

> **Wave 20 Release (`6ce794ec`, `cubit` v6 `HMMA_STALL=9 / PASS3C=0`, `0` excluded TUs, 106-file patch) — **`91.30% ± 6.01%` (`21 / 23` pass@1) on `VulcanBench` `coding-intelligence-index-v4`** (`--effort max`, `avg_total=0.8400`, `avg_func=0.9696`, `avg_sec=1.0000` `0` Bandit findings, `87.99M` tokens, **`97.88%` KV cache hit rate**, peak prompt **`1,048,405` tokens** at `98–128 tok/s`, `0` captures), OpenLLMs Intelligence Index v1 (`1,108` items): `85.10 / 100` pure `d=1` (`0` empty / `0` cut / `0` leaks on `298 tok/s` `GPTQ-NVFP4 + Q8_0 PLE` w/ `96.34%` HumanEval, `96.67%` AIME25, `93.33%` AIME26), `85.59 / 100` on Zero-4-Bit Official `BF16-HC + Q8_0-All` (`194 tok/s`), `85.32 / 100` on Native CUDA `Looped-Qwen4 v2.2` (`T=3`, `72L`, `0` LoRAs, `174 tok/s` NVFP4, `85.34%` W20 / `88.91%` W18 IFEval), and `86.67 / 100` with 1×-latency Parallel Best-of-3 across Sparks (`98.17%` HumanEval, `100.00%` AIME25, `96.67%` AIME26, `86.87%` GPQA, `88.50%` MMLU-Pro, `83.98%` BFCL v3, `5/5` `tool_audit` incl. Anthropic `/v1/messages`) — plus Wave 20 hard-measured **`4,156.5–4,216.8 tok/s` full-capacity `4× DP=4` `c=256` concurrency (`p95 = 1.97s / 1.84s` SLO PASS, `4,032.7` @ `c=192`, `3,986.8` @ `c=128`, `3,108.4` @ `c=64`, `1,081.6` @ `c=8`, `183.4` @ `c=1`, `0` captures)**, **`32,542.9 tok/s` 4× cold prefill** (`32K`), Wave 19 `2.72×` 8-world `voxel-race` (`125.37s`, `1,762.3` pk) & **`256/256` Mega-World `voxel-race` (`5,343.0 tok/s` agg peak, `1,836.7 tok/s` sustained = `3.69×` vs `DP=1` 64w, `0` errors)**, `102 / 102` programmatic intelligence, `3,024/3,024` E2E (`21/21`) + `30/30` CUDA parity + `compute-sanitizer` `0` errors + `16/16` router tests, `1M` lossless FP16 KV per Spark (`14.9M` cells, `+0 MiB` swap), and zero-downtime rolling Dreaming across 4× NVIDIA DGX Sparks (`512 GB`, `1,092 GB/s`).**

- **OpenLLMs Intelligence Index v1 (`1,108` items, `effort=xhigh`, `--reasoning-budget-tokens 65536 --answer-room 4096`) & `5 / 5` `tool_audit.py`:**
  - **Zero-4-Bit Official Alibaba `BF16-HC + Q8_0-All` (`58.1 GiB`, `basalt.spark_dp1_opt`, `194 tok/s` struct, `4,120 tok/s` `pp16k`, `524K` FP16 KV):** **`85.59 / 100` pure `d=1`** (`0` empty / `0` truncated / `0` leaks across `4.64M` tokens: `88.50%` MMLU-Pro, `83.98%` BFCL v3, `95.00%` AIME 25+26, `94.51%` HumanEval, `87.47%` IFEval, `86.36%` GPQA, `63.33%` APPS) and **`86.67 / 100`** (`86.77` W19, `+0.86` vs. Mac Studio M5 Ultra `T=3`) with 1×-latency parallel Wave 20 `qwen4-35b-a3b-best3` across 3 Sparks (**`98.17%` `161/164` HumanEval**, **`100.00%` AIME25 + `96.67%` AIME26 = `98.33%`**, **`86.87%` GPQA Diamond** [`89.90%` W19], `0/0/0`; honest note: `APPS -best3` `56.67%` & `MMLU -best3` `87.50%`, `0/0/0`).
  - **Native CUDA `Looped-Qwen4 v2.2` (`T=3`, `72L`, `0` LoRAs, `0 MiB` extra base weights, `22.81 MiB` adapter) inside Basalt:** **`85.32 / 100`** pure `T=3` (`0/0/0` across `1,108` items, `102.9+ tok/s` Q8-All / **`174 tok/s`** NVFP4, **`81 tok/s`** conv, **`4,858`** `pp16k`, `77/77` FP64 parity tests PASS, `0.000000` `spec0 == dflash2`, `5/5` `tool_audit`), setting a **new Qwen4-35B-A3B record on IFEval (`88.91%` W18; Wave 20 `85.34% ± 2.49%` across `614,982` tok @ `146.8` t/s, `0/0/0`)** and lifting **GPQA Diamond (`87.37%`, `+1.01 pp` vs. `d=1`)**.
  - **`GPTQ-NVFP4 + Q8_0 PLE` (`41.57 GiB`, `298 tok/s` struct, `9,499 tok/s` INT8 / `9,309 tok/s` FP16 `pp16k`, `1M` FP16 KV):** **`85.10 / 100` pure `d=1`** in Wave 20 (`0/0/0` leaks/empty/cut across all `1,108` items: **`96.34%` HumanEval-164**, **`96.67%` AIME25 + `93.33%` AIME26**, **`87.88%` IFEval**, **`86.50%` MMLU-Pro**, **`86.36%` GPQA Diamond**, **`83.59%` BFCL v3 `-auto`**, **`60.00%` APPS**; `85.98 / 100` W19 w/ `89.00%` MMLU-Pro & `66.67%` APPS; `85.91 / 100` pairing W20 `NVFP4 d=1` + W20 `-best3`).
- **`102 / 102 (100.00%)`** verified programmatic intelligence (`51/51` core via `-loop`, `30/30` extended hard gauntlet via `-max`, `21/21` `16K→1M` lossless FP16 KV needles) with zero-exec Python AST static verification & 256-stream HTTP keep-alive pooling in `qwen4_router.py` (`16/16` unit tests PASS)
- **Includes the Full 106-File Wave 20 Lossless GB10 Patch (`patches/basalt-gb10-dp1-opt.patch`, `6ce794ec`, `3,024/3,024` E2E parity + `30/30` dual-build CUDA unit parity PASS + `compute-sanitizer` `0` errors, `0` excluded `cubit` v6 TUs):**
  - Per-Spark single-stream speeds upgraded to **`298 ± 0 tok/s`** struct (`+32.7%`), **`138 ± 1 tok/s`** JSON grammar (`+38.8%`), **`107 ± 2 tok/s`** prose, **`9,499 tok/s`** INT8 / **`9,309 tok/s`** lossless FP16 `pp16384` (`+49.8%` / `+46.8%`), **`8,789 tok/s`** `pp65536` (`+48.1%`), **`581.2 tok/s`** at `c=8` per Spark (`+61.8%` over Flux v1.3.0), **`1,082.9 tok/s`** (`1,096.1` W19) at `c=64` per Spark (FULL SLO PASS, `0` post-startup graph captures!), **`174 tok/s`** NVFP4 Looped `T=3` (`4,858` `pp16k`), **`194 tok/s`** Zero-4-Bit `Official-Q8All` (`4,120` `pp16k`), hybrid 1D TMA Bulk MoE, zero-spill `UQ=16` QSA, `36.5 KiB` 2-CTA/SM bitwise FP16 `attn_chunk_v2`, zero-spill streaming GDN, forced-keep in-place & async GDN batch commit overlap (`cm_`/`cs_` race-free), `32 KiB` static-SMEM BF16 TC Split-K, fused `i8row` shared-expert `gate+up`, `combine4` `float4` `__ldcs` PDL, sparse tail-pass trim, 0-stall graph scheduler, **Native CUDA `Looped-Qwen4 v2.2`**, standalone zero-loan Vision arena (`0.69s`), OpenAI `/v1/completions` integer token-ID prompt support, and the `fence.proxy.async.shared::cta;` Blackwell TMA fix.
- **Hard-Measured `4×` Linear Cluster Scaling (`DP=4`, Wave 20 `6ce794ec`, Beats `4× vLLM TP=4` by `3.26×`–`6.4×`!):**
  - **Concurrency (`1M` FP16 KV/node, `0` captures):** `c=1` **`183.4 tok/s`** (`213.45` dec, **`0.20s`** p95 — `+5.6%` vs W19), `c=4` **`679.3 tok/s`** (`204.5` dec, `0.19s` p95), `c=8` **`1,081.6 tok/s`** (`160.3` dec, **`0.25s`** p95 — `+7.2%` vs W19), `c=16` **`1,514.0 tok/s`** (`118.3` dec/stream, **`0.31s`** p95 — **3.26× vs `4× vLLM TP=4`**), `c=32` **`2,336.7 tok/s`** (`89.9` dec, **`0.40s`** p95), `c=64` **`3,108.4 tok/s`** (`59.5` dec, **`0.65s`** p95), **`c=128` `3,986.8 tok/s`** (`37.9` dec, **`0.99s`** p95), `c=192` **`4,032.7 tok/s`** (`24.8` dec, `1.49s` p95), and **`c=256` max slots SLO PASS at `4,156.5–4,216.8 tok/s`** (`p95 = 1.97s / 1.84s`, `16.47` wall / **`19.58–19.71` dec/stream**, `256/256` zero errors — **`+101.3%` over baseline `2,094.9`**; initial sweep `4,141.5` hit `2.036s` p95).
  - **`4×` Parallel Cold Prefill (`4/4` recall at every rung):** **`31,727.7 tok/s`** (`16K`, `2.12s`), **`32,542.9 tok/s`** (`32K`, `4.14s`, **`+34.6%`** vs `24,185`), **`32,218.8 tok/s`** (`64K`, `8.39s`, **`+37.0%`**), **`29,238.0 tok/s`** (`128K`, `18.52s`, **`+32.8%`**).
  - **`VulcanBench` `coding-intelligence-index-v4` (`4× DP=4`, `--effort max`, `max-concurrency 4`):** **`91.30% ± 6.01%` (`21/23` pass@1)**, `avg_total = 0.8400 ± 0.0123`, `avg_func = 0.9696`, `avg_qual = 0.8039`, `avg_sec = 1.0000` (`0` Bandit findings), `87.99M` tokens (`82.72M` prompt, `5.27M` completion, `3,336` steps), **`97.88%` KV cache hit rate**, peak prompt **`1,048,405` tok** (`98–128 tok/s` >1M KV), `0` post-startup captures.
  - **Real-World 8-World `voxel-race` (`--thinking low`, 1080p60, Wave 19 `5f0b238d`):** **`DP=1`** `340.38s` (`744.8 pk`) -> **`DP=2`** `180.10s` (`1.89×`, `1,188.9 pk`) -> **`DP=4`** **`125.37s`** (**`2.72×` faster wall**, **`1,762.3 tok/s` agg peak**, `326.7 tok/s` single-world peak!).
  - **Full-SLO Mega-World `voxel-race` (`64`/`128`/`256` Concurrent Worlds, `--thinking low`, 1080p60, Wave 19 `5f0b238d`):** **`DP=1` (`64w`)** `498.2` avg / `1,783.5` pk (`64/64` OK) -> **`DP=2` (`128w`)** `979.1` avg (`1.97×`) / `2,755.8` pk (`128/128` OK) -> **`DP=4` (`256w`)** **`1,836.7 tok/s` sustained avg (`3.69×`!)** / **`5,343.0 tok/s` agg peak** (**`256/256` OK, `0` errors, `3.06M` out / `11.42M` prompt tokens, `0` post-startup graph captures**).
- **Full `1,037,428`-token (`1M`) Lossless FP16 KV per Spark:** `2,819.9 tok/s` prefill, `53.9–60.4 tok/s` decode at 1M depth, `3/3` needles, `28.2 GiB` RAM free/Spark, `+0 MiB` swap (`--prefill auto:16384`)
- **Includes:** Prefix-Aware 4-Spark Gateway (`qwen4-35b-a3b`, `-auto`, `-loop`, `-max`, `-best3`), Zero-Downtime Rolling Nighttime Dreaming Tiers 1–3, `0`-excluded-TU `cubit` v6 `sm_121a` build (`6ce794ec`), 44-second `Q8_0`-PLE pack upgrader, 84-second `Official-Q8All` builder, Native CUDA `Looped-Qwen4 v2.2` (`T=3`), AND our verified **Switchless 400G ConnectX-7 RoCEv2 Ring `vLLM TP=4`** reference recipe (`scripts/start_4x_vllm_tp4_roce.sh`).

### Sibling DGX Spark Cluster Repositories
- **1× DGX Spark:** `128 GB` unified | **`273 GB/s`** | `64` max streams | **`1,082.9 tok/s`** (`1,096.1` W19) `c=64` SLO PASS | **`9,499 tok/s`** pp16k (`9,309` FP16) | `64w` Mega `voxel-race` **`1,783.5` pk** — [Qwen4-35B-A3B-1x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-DGX-Spark)
- **2× DGX Spark (`DP=2`):** `256 GB` unified | **`546 GB/s`** | `128` max streams | **`2,133.0 tok/s`** `c=128` SLO PASS (`1.81s` p95!) | **`16,492.5 tok/s`** 2× 32K prefill | `128w` Mega `voxel-race` **`2,755.8` pk (`979.1` avg, `1.97×`)** — [Qwen4-35B-A3B-2x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-2x-DGX-Spark)
- **4× DGX Spark (`DP=4`, this repo):** `512 GB` unified | **`1,092 GB/s`** | `256` max streams | **`4,216.8 tok/s` `c=256` SLO PASS (`1.84s` p95; `4,254.9` W19)** | **`32,542.9 tok/s` 4× 32K prefill** | **`91.30% (21/23)` `VulcanBench cii-v4`** · **`256w` Mega `voxel-race` `5,343.0` pk (`1,836.7` avg, `3.69×`, W19)** — [Qwen4-35B-A3B-4x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark)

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

## 4× DGX Spark Max Concurrent Streams (`c=1` → `c=256`, Hard Measured Wave 20 `6ce794ec`)

Measured via `bench/bench_concurrency.py` across 4× DGX Sparks running Wave 20 `basalt.spark_dp1_opt` (`SHA256: 6ce794ec`, `--max-context 1048576 --max-running 64 --kv fp16` per node = `256` total slots, `max_tokens=256`, `0` post-startup graph captures). Simultaneous burst SLO is defined as `0` errors, `p95 TTFT < 2.0s`, and `>= 15 tok/s` wall per stream:

| Concurrent Streams (`c`) | Completed | Aggregate tok/s (Wave 20 vs. `cubit_v2`) | Per-Stream Wall | Per-Stream Decode | p50 TTFT | p95 TTFT | Burst SLO |
|---:|---:|---:|---:|---:|---:|---:|---|
| `1` | `1/1` | **`183.4 tok/s`** *(`+5.6%` vs W19 `173.7`)* | **`183.4 tok/s`** | **`213.5 tok/s`** | `0.20s` | `0.20s` | **PASS** |
| `4` | `4/4` | **`679.3 tok/s`** *(vs `508.6`, **`+33.6%`**)* | **`169.8 tok/s`** | **`204.5 tok/s`** | **`0.11s`** | **`0.19s`** | **PASS** |
| `8` | `8/8` | **`1,081.6 tok/s`** *(`+7.2%` vs W19, vs `822.4`, **`+31.5%`**)* | **`135.2 tok/s`** | **`160.3 tok/s`** | **`0.21s`** | **`0.25s`** | **PASS** |
| `16` | `16/16` | **`1,514.0 tok/s`** *(vs `1,093.5`, **`+38.5%`**)* | **`94.6 tok/s`** | **`118.3 tok/s`** | **`0.30s`** | **`0.31s`** | **PASS** |
| `32` | `32/32` | **`2,336.7 tok/s`** *(vs `1,427.7`, **`+63.7%`**)* | **`73.0 tok/s`** | **`89.9 tok/s`** | **`0.39s`** | **`0.40s`** | **PASS** |
| `64` | `64/64` | **`3,108.4 tok/s`** *(vs `1,628.3`, **`+90.9%`**)* | **`48.6 tok/s`** | **`59.5 tok/s`** | **`0.60s`** | **`0.65s`** | **PASS** |
| **`128`** | **`128/128`** | **`3,986.8 tok/s`** *(vs `2,090.7`, **`+90.7%`**)* | **`31.2 tok/s`** | **`37.9 tok/s`** | **`0.89s`** | **`0.99s`** | **PASS** |
| `192` | `192/192` | **`4,032.7 tok/s`** *(vs `1,835.7`, **`+119.7%`**)* | **`21.0 tok/s`** | **`24.8 tok/s`** | **`1.41s`** | **`1.49s`** | **PASS** |
| **`256` (Max Slots, 2× Verify)** | **`256/256`** | **`4,156.5–4,216.8 tok/s`** *(W19 `4,254.9`, vs `2,094.9`, **`+101.3%`**; init `4,141.5` @ `2.04s`)* | **`16.2–16.5 tok/s`** | **`19.6–19.7 tok/s`** | **`1.72–1.84s`** | **`1.84–1.97s`** | **FULL SLO PASS (0 err)** |

---

## 4× Parallel Cold Prefill, `VulcanBench cii-v4`, `voxel-race` Scaling & 16K → 1M Context Ladder

### 4× Parallel Cold Prefill (`bench/bench_parallel_prefill.py`, Wave 20 `6ce794ec`)

| Context Rung | Total Prompt Tokens | Per-Spark Tokens | Wall Time | 4× Aggregate Cold Prefill (vs. `cubit_v2`) | Recall |
|---|---:|---:|---:|---:|---:|
| **16K** | `67,388` | `16,847` | **`2.12s`** | **`31,727.7 tok/s`** *(+32.0% vs `24,032`)* | **4/4 (100%)** |
| **32K** | `134,876` | `33,719` | **`4.14s`** | **`32,542.9 tok/s`** *(+34.6% vs `24,185`)* | **4/4 (100%)** |
| **64K** | `270,444` | `67,611` | **`8.39s`** | **`32,218.8 tok/s`** *(+37.0% vs `23,525`)* | **4/4 (100%)** |
| **128K** | `541,584` | `135,396` | **`18.52s`** | **`29,238.0 tok/s`** *(+32.8% vs `22,017`)* | **4/4 (100%)** |

### `VulcanBench` `coding-intelligence-index-v4` (`4× DP=4`, Wave 20 `6ce794ec`, `--effort max`, `max-concurrency 4`)

Evaluated across all `23` autonomous multi-turn software engineering tasks in `coding-intelligence-index-v4` (`model=ollama:qwen4-35b-a3b`, `effort=max`, `max-steps=540`, lossless `--kv fp16`, `0` post-startup CUDA graph captures):
- **`pass@1`:** **`91.30% ± 6.01%` (`21 / 23` solved)** — `avg_total = 0.8400 ± 0.0123`, `avg_functional = 0.9696`, `avg_quality = 0.8039`, `avg_security = 1.0000` (`23/23` zero Bandit findings)
- **Scale & KV Reuse Telemetry:** `87,992,644` total tokens (`82,722,167` prompt, `5,270,477` completion across `3,336` steps), **`97.88%` KV cache hit rate** (`680.0M / 694.7M` cached prompt tokens), peak single-request prompt **`1,048,405` tokens** (within `171` tokens of Basalt's `1,048,576` max context, serving >1M KV at **`98–128 tok/s`**), `4/4` transient failover retries succeeded cleanly (`0` errored tasks), post-run `tool_audit.py` **`5/5` PASS**.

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

```bash
# 1. Build patched GB10 lossless + 0-excluded-TU cubit v6 sm_121 Basalt (`6ce794ec`) & splice Q8_0 PLE (sync across nodes over 200G ConnectX-7)
#    Automatically applies 106-file patches/basalt-gb10-dp1-opt.patch (adaptive 4+2+2 w8a8_vhead, bit-exact coalesced dense_sk, DFlash2 graphs, GDN split overlap)
./scripts/build_basalt_cubit.sh
python3 scripts/splice_ple_q8.py \
  --src ~/qwen4/models/basalt-jesdga/Qwen4-35B-A3B-NVFP4.basalt \
  --checkpoint ~/qwen4/models/qwen4-fp8 \
  --out ~/qwen4/models/spark-nvfp4-q8ple/Qwen4-35B-A3B-NVFP4-Q8PLE-Spark.basalt

# 2. Configure ConnectX-7 cluster peers & launch 4x DP=4 (1M FP16 KV, 256 max streams)
cp configs/spark_4x.env.example ~/qwen4/spark_4x.env
./scripts/start_4x_spark_dp4.sh                           # Default: NVFP4 + Q8_0 PLE
# Or Zero-4-Bit Official Alibaba BF16-HC + Q8_0-All (58.1 GiB, 85.59 pure d=1 / 86.67 best3):
# ./scripts/build_official_q8all_pack.sh && QWEN4_PACK=official-q8all ./scripts/start_4x_spark_dp4.sh
# Or Native CUDA Looped-Qwen4 v2.2 (T=3, 72L, 0 LoRAs, 88.91% IFEval record):
# QWEN4_PACK=official-q8all QWEN4_LOOP_ADAPTER=~/qwen4/models/looped-qwen4-v22/default_t3/loop_adapter_mlx.safetensors QWEN4_LOOP_T=3 ./scripts/start_4x_spark_dp4.sh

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
- **[kacper-daftcode/cubit](https://github.com/kacper-daftcode/cubit)** — Blackwell `sm_121a` SASS optimizer (`cubit` v6: `HMMA_STALL=9 / PASS3C=0`) used for our Wave 20 `basalt.spark_dp1_opt` build (`0` excluded TUs, `SHA256: 6ce794ec`).
- **[christopherowen](https://github.com/christopherowen)** — Early DGX Spark / ConnectX-7 community diagnostics and reference benchmarks.
- **Qwen Team (Alibaba Cloud)** — Official [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) weights and hybrid Gated DeltaNet + Qwen Sparse Attention + 20B PLE architecture.
