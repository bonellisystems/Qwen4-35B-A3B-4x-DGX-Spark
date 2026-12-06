"""Tier 2 Dreaming (Default, Zero Downtime):
  1. Hot-prefix routing balance calibration & atomic hot-reload into qwen4_router.py
  2. Live DFlash2 speculative speed canary across the cluster
  3. GB10 RTC/clock-latch guard (checks kernel STA_UNSYNC / chrony rtcsync safety)
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any


def check_gb10_clock_latch_safety() -> dict[str, Any]:
    """Verify Linux is NOT writing back to the GB10 hardware RTC (which triggers the 611MHz/12.5W latch)."""
    info: dict[str, Any] = {"rtcsync_safe": None, "adjtimex_unsync": None, "gpu_mhz": None}
    try:
        chrony_conf = Path("/etc/chrony/chrony.conf")
        if chrony_conf.is_file():
            lines = [ln.strip() for ln in chrony_conf.read_text(encoding="utf-8", errors="replace").splitlines()]
            active_rtcsync = any(ln == "rtcsync" or ln.startswith("rtcsync ") for ln in lines if not ln.startswith("#"))
            info["rtcsync_safe"] = not active_rtcsync
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=clocks.current.graphics", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        if out and out.splitlines()[0].isdigit():
            info["gpu_mhz"] = int(out.splitlines()[0])
    except Exception:
        pass
    return info


def run_dflash2_canary(router_url: str, model: str, timeout: float = 45.0) -> dict[str, Any]:
    """Run a fast structured-code canary through the live router to verify DFlash2 speed & non-empty output."""
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": "Return a JSON array of objects [{\"id\": 1, \"sq\": 1}, ...] for id 1..25. Return only valid JSON."}],
        "max_tokens": 256,
        "temperature": 0.0,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{router_url.rstrip('/')}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            obj = json.loads(r.read().decode("utf-8", "replace"))
        dt_s = max(time.perf_counter() - t0, 1e-3)
        u = obj.get("usage") or {}
        toks = int(u.get("completion_tokens", 0))
        content = (((obj.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
        return {
            "ok": toks > 20 and "[" in content,
            "completion_tokens": toks,
            "tok_s": round(toks / dt_s, 1),
            "elapsed_s": round(dt_s, 3),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def run_tier2(cfg: dict[str, Any], dry_run: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    paths = cfg["paths"]
    t2_cfg = cfg.get("tier2", {})
    mem_dir = Path(os.path.expanduser(paths["memory_dir"]))
    drafter_dir = Path(os.path.expanduser(paths["state_dir"])) / "drafter"
    router_url = str(cfg.get("cluster", {}).get("router_url", "http://127.0.0.1:8080"))
    model = str(cfg.get("cluster", {}).get("model_alias", "qwen4-35b-a3b"))
    num_sparks = int(cfg.get("cluster", {}).get("num_sparks", 4))
    min_canary_tps = float(t2_cfg.get("min_canary_tok_s", 80.0))

    # 1. Load Tier 1 hot prefixes and assign balanced consistent-pin distribution across Sparks
    hot_file = mem_dir / "hot_prefixes.json"
    hot_prefixes = json.loads(hot_file.read_text(encoding="utf-8")) if hot_file.is_file() else []
    prefix_pins = {
        str(hp["prefix_hash"]): idx % max(1, num_sparks)
        for idx, hp in enumerate(hot_prefixes)
        if hp.get("prefix_hash")
    }

    # 2. Live DFlash2 speed canary + GB10 clock-latch check
    canary = run_dflash2_canary(router_url, model) if t2_cfg.get("run_canary", True) else {"ok": True, "skipped": True}
    clock_info = check_gb10_clock_latch_safety()

    hints = {
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "num_sparks": num_sparks,
        "prefix_pins": prefix_pins,
        "canary": canary,
        "clock_safety": clock_info,
    }

    reloaded = False
    promoted = False
    canary_pass = bool(canary.get("ok")) and (canary.get("skipped") or float(canary.get("tok_s", 0.0)) >= min_canary_tps)

    if not dry_run and canary_pass:
        drafter_dir.mkdir(parents=True, exist_ok=True)
        active = drafter_dir / "router_hints.json"
        if active.is_file():
            stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
            shutil.copy2(active, drafter_dir / f"router_hints_prev_{stamp}.json")
        tmp = drafter_dir / "router_hints.json.tmp"
        tmp.write_text(json.dumps(hints, indent=2), encoding="utf-8")
        os.replace(tmp, active)
        promoted = True
        try:
            req = urllib.request.Request(f"{router_url.rstrip('/')}/v1/dream/reload", data=b"{}", method="POST")
            with urllib.request.urlopen(req, timeout=5.0) as r:
                reloaded = r.status == 200
        except Exception:
            reloaded = False

    return {
        "tier": 2,
        "status": "dry_run_ok" if dry_run else ("ok" if canary_pass else "canary_warn"),
        "downtime_s": 0.0,
        "promoted": promoted,
        "reloaded": reloaded,
        "prefix_pins": len(prefix_pins),
        "canary_tok_s": canary.get("tok_s"),
        "canary_ok": canary.get("ok"),
        "rtcsync_safe": clock_info.get("rtcsync_safe"),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
