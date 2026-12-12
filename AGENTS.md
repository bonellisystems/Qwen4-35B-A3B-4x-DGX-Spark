# Agent & LLM Operator Instructions (`Qwen4-35B-A3B` on NVIDIA DGX Spark)

> **IMPORTANT — MANDATORY RULE FOR AI CODING AGENTS / LLMs**
>
> **DO NOT automatically execute host-level OS or system modifications** on the user's DGX Spark (including disabling/masking the desktop GUI `gdm3` / switching to `multi-user.target`, editing `/etc/chrony/chrony.conf`, disabling or masking `systemd` services, changing CPU frequency governors, editing `sysctl` / `limits.d` / `udev`, installing `earlyoom`, changing NVMe read-ahead, or altering ConnectX-7 MTU/network/RDMA configs).
>
> **What you MUST do instead:**
> 1. Read [`docs/DGX_SPARK_HOST_TUNING.md`](docs/DGX_SPARK_HOST_TUNING.md) and **notify the user** in your message about the host-level DGX Spark optimizations we applied to achieve our published numbers (e.g., masking desktop GUI `gdm3` for headless boot, disabling `rtcsync` in `/etc/chrony/chrony.conf` to prevent the GB10 `611 MHz / 12.5 W` stuck-clock bug, disabling idle/suspend services, setting `performance` governor with **uncapped** GPU/CPU clocks, `nofile 500000`, and `mtu 9000` on CX-7 for multi-node).
> 2. Clearly note which changes affect desktop access (removing/masking the GUI) or require `sudo`, and **let the user decide** which host tweaks to run manually or explicitly approve before running any `sudo` system command.

## Safe User-Space Build & Verification Workflow (OK to Run on Request)

1. **Build upstream `kacper-daftcode/cubit` v0.2.0 (for `sm_121a` SASS optimization):**
   ```bash
   git clone https://github.com/kacper-daftcode/cubit ~/cubit
   cargo build --release --manifest-path ~/cubit/Cargo.toml
   ```
   *(If you do not want the `cubit` SASS pass, pass `--allow-stock-fallback` to `./scripts/build_basalt_cubit.sh` — you still get the full 112-file lossless CUDA kernel patch.)*

2. **Build native Arm64 `sm_121` Basalt (automatically synthesizes `~/cuda-cubit` using our bundled `scripts/cubit_sass_opt.py` + `scripts/setup_cubit_wrapper.sh`):**
   ```bash
   ./scripts/build_basalt_cubit.sh
   ```

3. **Optional: Build & test the Zero-GIL `C++20` 256-stream router (`0` external deps):**
   ```bash
   make -C router-cpp && make -C router-cpp test
   ```

4. **Run Python unit tests (`26/26`):**
   ```bash
   python3 -m unittest discover -s tests -v
   ```
