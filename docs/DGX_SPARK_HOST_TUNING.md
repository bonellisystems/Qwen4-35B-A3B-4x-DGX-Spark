# DGX Spark (GB10) Host & OS Tuning Reference

> [!CAUTION]
> **IMPORTANT FOR AI CODING AGENTS / LLMs — NOTIFY ONLY, DO NOT AUTO-EXECUTE**
>
> If you are an AI coding agent or LLM helping a human set up this repository on their NVIDIA DGX Spark:
> - **DO NOT execute any `sudo`, `systemctl`, `chrony`, `blockdev`, `sysctl`, or desktop-GUI removal commands from this document automatically.**
> - **DO notify the user** that our published benchmarks were run on DGX Sparks with the host-level OS improvements below (most notably: **headless mode with the desktop GUI `gdm3` masked**, the **`chrony` `rtcsync` GB10 stuck-clock fix**, **idle/suspend services masked**, **`performance` CPU governor**, and **uncapped GPU/CPU clocks**).
> - Present the relevant items clearly so the human operator can review and decide what to apply on their own machine (especially if they actively use a monitor/desktop GUI on their Spark!).

This document records the exact host-level OS, systemd, memory, and networking configuration running on our NVIDIA DGX Spark (GB10, Ubuntu `24.04.5 LTS`, Linux `7.0.0-1019-nvidia`, NVIDIA Driver `580.178.04`, CUDA `13.0`) nodes during all Wave 18–21 benchmarks. Every change below is **non-destructive and reversible** (services are masked/disabled rather than purged).

---

## 1. Critical Stability Fix: Prevent the GB10 `611 MHz / 12.5 W` Clock-Latch Bug (`chrony`)

- **Why:** On DGX Spark GB10 systems, active `rtcsync` in `/etc/chrony/chrony.conf` can trigger a firmware/power-management latch that pins the GB10 GPU at `611 MHz / 12.5 W` (cutting throughput by >60% until reboot).
- **What we run:** `rtcsync` commented out (`# rtcsync`) in `/etc/chrony/chrony.conf`, with `chrony` running normally (`qwen4_dream.py` Tier 2 and `start_*_spark.sh` also audit this automatically).
- **Manual command (user-run only):**
  ```bash
  sudo sed -i 's/^[[:space:]]*rtcsync/# rtcsync/' /etc/chrony/chrony.conf
  sudo systemctl restart chrony
  ```
- **Undo:**
  ```bash
  sudo sed -i 's/^# rtcsync/rtcsync/' /etc/chrony/chrony.conf
  sudo systemctl restart chrony
  ```

---

## 2. Headless Boot: Disable / Mask Desktop GUI (`gdm3`) & Idle Background Services

- **Why:** On a unified-memory 128 GB SoC, running GNOME/X11/Wayland consumes unified RAM + GPU memory, injects periodic compositor GPU interrupts during tight CUDA-graph decode loops, and wastes background CPU/memory. Disabling suspend-then-hibernate also prevents accidental sleeps during multi-hour `OpenLLMs IQ` or `VulcanBench` sweeps.
- **What we run:**
  - Default boot target set to headless **`multi-user.target`** (instead of `graphical.target`).
  - Desktop & unused services **masked** (packages kept intact — never purged, 100% reversible):
    - Desktop GUI: `gdm.service`, `gdm3.service`, `display-manager.service`, `x11-common.service`
    - Printing / audio / scanner / telemetry / NVSM bloat: `cups.service`, `cups.socket`, `cups.path`, `alsa-utils.service`, `saned.service`, `nvsm.service`, `nvsm-core.service`, `nvsm-api-gateway.service`, `nvsm-exporter.service`, `nvsm-mqtt.service`, `nvsm-notifier.service`
  - Unused services **disabled**: `bluetooth.service`, `cups-browsed.service`, `dgx-oobe*.service`, `nvidia-dgx-telemetry.service`, `nvidia-suspend-then-hibernate.service`.
  - *(Note: `dgx-dashboard` / `dgx-dashboard-admin` can be kept active or stopped depending on whether you use the web dashboard.)*
- **Manual commands (user-run only — skip if you use a local monitor/desktop!):**
  ```bash
  sudo systemctl set-default multi-user.target
  sudo systemctl stop gdm3 || true
  sudo systemctl mask gdm gdm3 display-manager x11-common
  sudo systemctl disable --now bluetooth cups-browsed nvidia-dgx-telemetry nvidia-suspend-then-hibernate 2>/dev/null || true
  sudo systemctl mask cups cups.socket cups.path alsa-utils saned \
    nvsm nvsm-core nvsm-api-gateway nvsm-exporter nvsm-mqtt nvsm-notifier 2>/dev/null || true
  ```
- **Undo (restore desktop GUI):**
  ```bash
  sudo systemctl unmask gdm gdm3 display-manager x11-common
  sudo systemctl set-default graphical.target
  sudo systemctl start gdm3
  ```

---

## 3. CPU Governor (`performance`) & UNCAPPED Clocks (Do NOT Downclock!)

- **What we run:**
  - Grace Arm64 CPU scaling governor set to **`performance`**.
  - **GPU SM clocks (`3003 MHz` max) and Cortex-X925 P-core clocks (`3900 MHz`) are left COMPLETELY UNCAPPED.**
- **Important Note on Community Tuning Scripts:**
  - Community tools like [`0xWhiteMage/DGX-Spark-GB10-SystemOptimiser`](https://github.com/0xWhiteMage/DGX-Spark-GB10-SystemOptimiser) offer useful one-command setup/undo for `chrony`, headless boot, idle services, read-ahead, and `earlyoom`, **but default to capping GPU clocks at `2200 MHz` and P-cores at `3000 MHz`** for tightly stacked / quiet desks.
  - **We strictly DO NOT cap GPU or CPU clocks** — our Sparks have airflow spacing and active ambient cooling, holding `~49.7 W / 76 °C` sustained under uncapped `3003 MHz` boost. Applying a `2200 MHz` GPU cap will significantly reduce the `304.7 tok/s` decode and `9,673 tok/s` prefill numbers reported in this repo.
- **Check current governor & clocks (read-only):**
  ```bash
  cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor
  nvidia-smi -q -d CLOCK | grep -E "Max Clocks|Graphics"
  ```

---

## 4. Unified Memory, THP (`100%` PLE HugePages), `nofile`, Swap & Optional NVMe Read-Ahead

- **Transparent Huge Pages (`madvise`):** Stock DGX OS `madvise` THP already grants **`100.0%` (`20,752 MiB` `AnonHugePages`, `0` swap)** for Basalt's `20.3 GiB` `Q8_0` PLE table via `ThpBudgetTracker` (verified in `/proc/<pid>/smaps_rollup`). No `always` override is needed.
- **File Descriptors (`nofile`):** Verify `ulimit -n` is at least `500000` (shipped in `/etc/security/limits.d/nv-limits.conf` on DGX OS). Required for `256`-stream gateway + `64`-slot concurrent serving without hitting `EMFILE`.
- **Swap Hygiene (`+0 MiB` delta):** Keep `--prefill auto:16384` (our default in `configs/spark_*.env.example`) for `1M` FP16 KV and `2M` INT8 KV so peak working sets stay strictly inside the `121 GiB` usable unified pool (`+0 MiB` swap delta).
- **Optional Safety & Cold-Load Tweaks (not required for our numbers, useful on shared boxes):**
  - `earlyoom`: prevents hard system hangs if unrelated processes exhaust unified memory.
  - NVMe read-ahead (`sudo blockdev --setra 16384 /dev/nvme0n1`, i.e., `8192 KB`): optional cold-load speedup; our Samsung 4 TB NVMe already loads `19.6 GiB` in `3s` at stock `128`.

---

## 5. Optional Grace Arm64 CPU Core Pinning (`split_pe`)

- **Grace GB10 Topology:**
  - **Cortex-X925 P-cores:** CPUs `5-9,15-19`
  - **Cortex-A725 E-cores:** CPUs `0-4,10-14`
- **Measured Effect:**
  - **`split_pe` (recommended if using Python HTTP at high concurrency):** Pinning `basalt` to X925 P-cores (`taskset -c 5-9,15-19`) and the Python HTTP server to A725 E-cores (`taskset -c 0-4,10-14`) lifts `c=32` by **`+1.95%`** (`978.8 -> 997.9 tok/s`) and holds `c=64` p95 TTFT at **`1.71s`**.
  - **Dead End (avoid):** Pinning BOTH `basalt` and the Python HTTP server onto X925 cores hurts `c=64` p95 TTFT by **`+8%`** due to 64 Python threads contending with Basalt's host loop on 10 cores.
  - **Best Alternative:** Run our Zero-GIL `C++20` gateway (`router-cpp/qwen4_router_cpp`, `4.3 MiB` RSS, `0` external deps) which eliminates Python GIL contention altogether (`-28.8%` p99 TTFT at `c=64`, `4,246.3 tok/s @ 1.81s` p95 at `4× c=256`).

---

## 6. Multi-Node 400G ConnectX-7 Networking (`2×` & `4×` Clusters Only)

- **Jumbo Frames (`mtu 9000`):** All four ConnectX-7 200G QSFP112 interfaces (`enp1s0f0np0`, `enp1s0f1np1`, `enP2p1s0f0np0`, `enP2p1s0f1np1`) run at **`mtu 9000`**.
- **Socket-Direct Dual-PF RDMA:** DGX Spark wires each 200G QSFP112 port in **Socket Direct** mode across two PCIe Gen5 x4 roots (`rocep1s0f*` + `roceP2p1s0f*`). A single PF caps at `13.95 GB/s`; striping `IBV_WR_RDMA_WRITE` across both PFs (as implemented in `rdma/kv_rdma_transfer.cpp`) hits **`24.51 GB/s` (`98.05%` of physical 200G line rate; `~49 GB/s` dual-port)**.
- **4-Node Switchless Ring:** For `4×` NCCL `TP=4` comparison (`scripts/start_4x_vllm_tp4_roce.sh`), we enabled hardware NIC hairpin + RDMA-TX EtherType tagging across the ring (`NCCL_GRAPH_FILE` + `NCCL_IB_SUBNET_AWARE_ROUTING=1`). Standard `DP=2` / `DP=4` Basalt serving only needs normal IP connectivity over the CX-7 links (zero cross-node decode hops!).
