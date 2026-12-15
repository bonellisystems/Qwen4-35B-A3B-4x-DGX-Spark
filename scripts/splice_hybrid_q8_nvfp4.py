#!/usr/bin/env python3
"""splice_hybrid_q8_nvfp4.py — Promote Top-K KL-sensitive MoE layers from NVFP4 to lossless Q8_0.

Reads an existing Qwen4-35B-A3B NVFP4 (+ Q8_0 PLE + DFlash2 + dense_i8 + head_i8 + hc_fp8) .basalt
pack and an official Qwen/Qwen4-35B-A3B-FP8 (or BF16) checkout. For the selected Top-K MoE layer
indices (e.g. ranked by Morrowmake/fitq 2-point FP32 KL sensitivity), dequantizes those layers'
routed experts from the official checkpoint and encodes them as lossless Q8_0 (32-value blocks,
fp16 scale, ggml reference rounding). Every non-selected layer's GPTQ NVFP4 experts and every
other section (Q8_0 PLE, dense_i8, head_i8, hc_fp8, dflash2, mtp, vision, tokenizer) are copied
byte-for-byte, `experts.layout` and `meta` are updated cleanly, and all SHA-256 section checksums
are verified.

Usage:
  python3 scripts/splice_hybrid_q8_nvfp4.py \
    --basalt-dir ~/qwen4/basalt \
    --src ~/qwen4/models/spark-nvfp4-q8ple/Qwen4-35B-A3B-NVFP4-Q8PLE-Spark.basalt \
    --checkpoint ~/qwen4/models/qwen4-fp8 \
    --q8-layers 0,1,2,3,38,39 \
    --out ~/qwen4/models/fitq-hybrid-q8-nvfp4/Qwen4-35B-A3B-FITQ-Hybrid-NVFP4-Top6Q8-Spark.basalt
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import sys
import time
from pathlib import Path

# Globals initialized in worker processes so Basalt tools path is available.
_BASALT_DIR: str = ""


def _init_worker(basalt_dir: str) -> None:
    global _BASALT_DIR
    _BASALT_DIR = basalt_dir
    for sub in ("tools", "tools/convert"):
        p = str(Path(basalt_dir) / sub)
        if p not in sys.path:
            sys.path.insert(0, p)


def _q8_expert_batch(args: tuple[list, int]) -> bytes:
    """Quantize a contiguous batch of experts [gate_proj, up_proj, down_proj] to Q8_0 blobs."""
    import checkpoint as C
    import model_sections as S

    entries, expected_blob = args
    out = bytearray()
    for ex_entries in entries:
        buf = bytearray()
        for ent in ex_entries:
            x = C._source_matrix(ent)
            if isinstance(x, str):
                raise RuntimeError(f"expert matrix load failed: {x}")
            buf.extend(S.q8_0(x))
        if len(buf) != expected_blob:
            raise RuntimeError(f"Q8_0 expert blob size mismatch: got {len(buf)}, expected {expected_blob}")
        out.extend(buf)
    return bytes(out)


def slice_reader(path: Path, abs_off: int, length: int, chunk: int = 32 << 20):
    with open(path, "rb") as f:
        f.seek(abs_off)
        rem = length
        while rem > 0:
            buf = f.read(min(chunk, rem))
            if not buf:
                raise EOFError(f"unexpected EOF reading {path}")
            yield buf
            rem -= len(buf)


def parse_experts_layout(text: str) -> tuple[int, list[tuple[int, int, int, int, int]]]:
    """Parse Basalt `experts.layout` (v6) -> (n_expert, [(layer, gu_type, d_type, offset, blob_bytes), ...])."""
    n_expert = None
    rows: list[tuple[int, int, int, int, int]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            m = re.search(r"\(n_expert\s+(\d+)", line)
            if m:
                n_expert = int(m.group(1))
            continue
        parts = line.split()
        if len(parts) < 5:
            raise ValueError(f"Malformed experts.layout line: {raw_line!r}")
        l, gt, dt, off, blob = (int(parts[i]) for i in range(5))
        rows.append((l, gt, dt, off, blob))
    if n_expert is None:
        raise ValueError("Could not find n_expert in experts.layout header")
    rows.sort(key=lambda r: r[0])
    return n_expert, rows


def parse_layer_list(spec: str, n_layers: int) -> list[int]:
    out: set[int] = set()
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if "-" in tok:
            a_s, b_s = tok.split("-", 1)
            a, b = int(a_s), int(b_s)
            if a > b:
                raise ValueError(f"Invalid layer range {tok!r}")
            for idx in range(a, b + 1):
                out.add(idx)
        else:
            out.add(int(tok))
    bad = [x for x in out if x < 0 or x >= n_layers]
    if bad:
        raise ValueError(f"Layer index out of [0, {n_layers - 1}]: {bad}")
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Splice lossless Q8_0 routed experts for Top-K sensitive layers into a Basalt NVFP4 pack"
    )
    ap.add_argument("--basalt-dir", default=os.path.expanduser("~/qwen4/basalt"))
    ap.add_argument("--src", required=True, help="Source .basalt pack (e.g. NVFP4-Q8PLE-Spark.basalt)")
    ap.add_argument("--checkpoint", required=True, help="Official Qwen/Qwen4-35B-A3B-FP8 (or BF16) checkpoint dir")
    ap.add_argument("--q8-layers", default=None, help="Comma/range list of layers to promote to Q8_0 (e.g. 0,1,2,3,38,39)")
    ap.add_argument("--sensitivity-json", default=None, help="Optional fitq sensitivity.json (used with --top-k)")
    ap.add_argument("--top-k", type=int, default=None, help="Select Top-K layers from --sensitivity-json")
    ap.add_argument("--out", required=True, help="Destination .basalt output path")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    ap.add_argument("--batch", type=int, default=16, help="Experts per worker batch (default: 16)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    basalt_dir = Path(os.path.expanduser(args.basalt_dir)).resolve()
    sys.path.insert(0, str(basalt_dir / "tools"))
    sys.path.insert(0, str(basalt_dir / "tools/convert"))

    import checkpoint as C
    import model_sections as S
    from convert import Job, ModelWriter, Stream, TENSOR_ALIGN
    from model_file import ModelFile

    src = Path(os.path.expanduser(args.src)).resolve()
    ck_dir = Path(os.path.expanduser(args.checkpoint)).resolve()
    out = Path(os.path.expanduser(args.out)).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not args.force:
        raise SystemExit(f"Output already exists (pass --force to overwrite): {out}")

    t0 = time.time()
    base = ModelFile(str(src))
    meta = json.loads(base.read("meta"))
    old_layout_txt = base.read("experts.layout").decode("utf-8")
    n_expert, old_rows = parse_experts_layout(old_layout_txt)
    n_layers = len(old_rows)

    if args.q8_layers is not None:
        q8_layers = parse_layer_list(args.q8_layers, n_layers)
    elif args.sensitivity_json is not None and args.top_k is not None:
        script_dir = Path(__file__).resolve().parent
        if str(script_dir) not in sys.path:
            sys.path.insert(0, str(script_dir))
        import fitq_rank_layers as frl

        sens_doc = json.loads(Path(os.path.expanduser(args.sensitivity_json)).read_text(encoding="utf-8"))
        ranked = frl.rank_expert_layers(sens_doc, n_layers=n_layers)
        q8_layers = frl.select_top_k_layers(ranked, args.top_k)
    else:
        raise SystemExit("Must pass either --q8-layers or (--sensitivity-json and --top-k)")

    q8_set = set(q8_layers)
    ck = C.Checkpoint(str(ck_dir))
    ck_exp = C.CheckpointExperts(ck)
    if ck_exp.n_layers != n_layers or ck_exp.n_expert != n_expert:
        raise SystemExit(
            f"Checkpoint geometry mismatch: ck=({ck_exp.n_layers}, {ck_exp.n_expert}) vs pack=({n_layers}, {n_expert})"
        )
    tc = ck.text
    h, ff = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
    if h % 32 or ff % 32:
        raise SystemExit(f"Q8_0 requires multiples of 32 (got hidden={h}, ff={ff})")
    q8_type_id = int(C.TYPE_ID["Q8_0"])
    q8_blob_bytes = 2 * ff * (h // 32 * 34) + h * (ff // 32 * 34)

    new_layout: list[tuple[int, int, int, int, int]] = []
    cur_off = 0
    for l, gt, dt, _old_off, old_blob in old_rows:
        if l in q8_set:
            new_layout.append((l, q8_type_id, q8_type_id, cur_off, q8_blob_bytes))
            cur_off += n_expert * q8_blob_bytes
        else:
            new_layout.append((l, gt, dt, cur_off, old_blob))
            cur_off += n_expert * old_blob

    new_experts_total = cur_off
    new_layout_bytes = S.nvfp4_layout_text(n_expert, new_experts_total, new_layout)

    old_experts_off, old_experts_sz, _ = base.sections["experts"]
    delta_gib = (new_experts_total - old_experts_sz) / (1 << 30)
    print(
        f"Hybrid splice plan: {len(q8_layers)}/{n_layers} layers -> Q8_0 {q8_layers} | "
        f"experts {old_experts_sz / (1 << 30):.3f} -> {new_experts_total / (1 << 30):.3f} GiB ({delta_gib:+.3f} GiB)"
    )

    partial = out.with_suffix(".basalt.part")
    partial.unlink(missing_ok=True)

    def stream_hybrid_experts(pool: multiprocessing.pool.Pool):
        for l, _gt, _dt, old_off, old_blob in old_rows:
            if l in q8_set:
                t_l = time.time()
                batches = [
                    (ck_exp.entries[l][s : s + args.batch], q8_blob_bytes)
                    for s in range(0, n_expert, args.batch)
                ]
                layer_written = 0
                for chunk in pool.imap(_q8_expert_batch, batches):
                    layer_written += len(chunk)
                    yield chunk
                assert layer_written == n_expert * q8_blob_bytes
                print(
                    f"  layer {l:2d}: quantized {n_expert} experts -> Q8_0 "
                    f"({layer_written / (1 << 20):.1f} MiB) in {time.time() - t_l:.2f}s",
                    flush=True,
                )
            else:
                layer_bytes = n_expert * old_blob
                yield from slice_reader(src, old_experts_off + old_off, layer_bytes)

    with multiprocessing.Pool(
        args.workers, initializer=_init_worker, initargs=(str(basalt_dir),)
    ) as pool:
        w = ModelWriter(str(partial))
        job = Job(w)
        ok = False
        try:
            for sec_name in base.names():
                if sec_name == "meta":
                    continue
                if sec_name == "experts":
                    t_e = time.time()
                    w.add_parts(
                        "experts",
                        [Stream(new_experts_total, stream_hybrid_experts(pool))],
                        TENSOR_ALIGN,
                    )
                    job._report("experts", w.entries[-1][2], time.time() - t_e)
                elif sec_name == "experts.layout":
                    t_l = time.time()
                    w.add_parts("experts.layout", [new_layout_bytes], TENSOR_ALIGN)
                    job._report("experts.layout", w.entries[-1][2], time.time() - t_l)
                else:
                    off, sz, _ = base.sections[sec_name]
                    t_s = time.time()
                    w.add_parts(sec_name, [Stream(sz, slice_reader(src, off, sz))], TENSOR_ALIGN)
                    job._report(sec_name, w.entries[-1][2], time.time() - t_s)

            meta["name"] = out.stem
            conv_entry = {
                "method": "sensitivity-guided hybrid NVFP4 + Top-K Q8_0 routed experts (blocks of 32, fp16 d = amax / 127)",
                "q8_0_layers": q8_layers,
                "nvfp4_layers": [l for l in range(n_layers) if l not in q8_set],
                "q8_0_blob_bytes": q8_blob_bytes,
                "source_pack": src.name,
                "source_checkpoint": ck_dir.name,
            }
            if args.sensitivity_json:
                conv_entry["sensitivity_json"] = Path(args.sensitivity_json).name
            if isinstance(meta.get("conversions"), dict):
                meta["conversions"]["hybrid_experts_q8_0"] = conv_entry
            else:
                meta["conversions"] = {"hybrid_experts_q8_0": conv_entry}
            meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
            w.add_parts("meta", [meta_bytes], TENSOR_ALIGN)
            w.close()
            ok = True
        finally:
            if not ok:
                try:
                    w.f.close()
                except OSError:
                    pass
                partial.unlink(missing_ok=True)

    S.publish_pack(partial, out, True)
    print(f"DONE in {time.time() - t0:.1f}s -> {out} ({out.stat().st_size / (1 << 30):.3f} GiB)")

    mf = ModelFile(str(out))
    for sec in mf.names():
        assert mf.verify(sec), f"SHA-256 verification failed for section {sec!r}!"
    print(f"VERIFIED: all {len(mf.names())} section SHA-256 checksums OK!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
