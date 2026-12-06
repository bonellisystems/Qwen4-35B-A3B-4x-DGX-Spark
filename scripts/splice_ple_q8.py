#!/usr/bin/env python3
"""splice_ple_q8.py — Upgrade a Qwen4-35B-A3B .basalt pack's 20B PLE table from IQ4_NL to lossless Q8_0.

Reads the FP8 Per-Layer Embedding (PLE) n-gram shards from an official Qwen/Qwen4-35B-A3B-FP8
checkout, converts them to Q8_0 (ggml reference rounding, 20.27 GiB), copies all other sections
(GPTQ NVFP4 experts, dense_i8, head_i8, hc_fp8, dflash2, vision/mmproj, tokenizer) byte-for-byte,
and verifies SHA-256 section checksums on completion.

Usage:
  python3 scripts/splice_ple_q8.py \
    --basalt-dir ~/qwen4/basalt \
    --src ~/qwen4/models/basalt-jesdga/Qwen4-35B-A3B-NVFP4.basalt \
    --checkpoint ~/qwen4/models/qwen4-fp8 \
    --out ~/qwen4/models/spark-nvfp4-q8ple/Qwen4-35B-A3B-NVFP4-Q8PLE-Spark.basalt
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path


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


def main() -> int:
    ap = argparse.ArgumentParser(description="Splice lossless Q8_0 PLE from Qwen4-35B-A3B-FP8 into a Basalt NVFP4 pack")
    ap.add_argument("--basalt-dir", default=os.path.expanduser("~/qwen4/basalt"))
    ap.add_argument("--src", required=True, help="Source .basalt pack (e.g. jesdga GPTQ NVFP4 + DFlash2)")
    ap.add_argument("--checkpoint", required=True, help="Official Qwen/Qwen4-35B-A3B-FP8 directory")
    ap.add_argument("--out", required=True, help="Destination .basalt output path")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 8))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    basalt_dir = Path(os.path.expanduser(args.basalt_dir))
    sys.path.insert(0, str(basalt_dir / "tools"))
    sys.path.insert(0, str(basalt_dir / "tools/convert"))

    import checkpoint as C
    import model_sections as S
    from convert import Job, ModelWriter, Stream, TENSOR_ALIGN
    from model_file import ModelFile

    src = Path(os.path.expanduser(args.src))
    ck_dir = Path(os.path.expanduser(args.checkpoint))
    out = Path(os.path.expanduser(args.out))
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not args.force:
        raise SystemExit(f"Output already exists (pass --force to overwrite): {out}")

    t0 = time.time()
    base = ModelFile(str(src))
    meta = json.loads(base.read("meta"))
    ple_name = "per_layer_token_embd.weight"
    old_ple = meta["tensors"][ple_name]
    ple_dim = int(old_ple["shape"][0])
    print(f"Source PLE: {old_ple} (dim={ple_dim})")

    ck = C.Checkpoint(str(ck_dir))
    ple = C.ple_table(ck, ple_dim, quant="q8_0")
    print(f"New Q8_0 PLE: type={ple.type_name} id={ple.type_id} shape={[ple.dim, ple.rows]} bytes={ple.nbytes / (1<<30):.3f} GiB")

    gguf_off, _, _ = base.sections["gguf"]
    tens_by_off = sorted(meta["tensors"].items(), key=lambda kv: kv[1]["offset"])

    partial = out.with_suffix(".basalt.part")
    partial.unlink(missing_ok=True)

    with multiprocessing.Pool(args.workers) as pool:
        w = ModelWriter(str(partial))
        job = Job(w)
        ok = False
        try:
            for sec_name in base.names():
                if sec_name == "meta":
                    continue
                if sec_name == "gguf":
                    t_g = time.time()
                    parts = []
                    names = []
                    for tname, tinfo in tens_by_off:
                        names.append(tname)
                        if tname == ple_name:
                            parts.append(Stream(ple.nbytes, ple.chunks(pool)))
                        else:
                            parts.append(Stream(tinfo["bytes"], slice_reader(src, gguf_off + tinfo["offset"], tinfo["bytes"])))
                    offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
                    job._report("gguf", w.entries[-1][2], time.time() - t_g)
                    new_offs = dict(zip(names, offs))
                    for tname, tinfo in meta["tensors"].items():
                        tinfo["offset"] = int(new_offs[tname])
                    meta["tensors"][ple_name] = {
                        "type": ple.type_name,
                        "type_id": int(ple.type_id),
                        "shape": [int(ple.dim), int(ple.rows)],
                        "bytes": int(ple.nbytes),
                        "offset": int(new_offs[ple_name]),
                    }
                else:
                    off, sz, _ = base.sections[sec_name]
                    t_s = time.time()
                    w.add_parts(sec_name, [Stream(sz, slice_reader(src, off, sz))], TENSOR_ALIGN)
                    job._report(sec_name, w.entries[-1][2], time.time() - t_s)

            meta["name"] = out.stem
            if isinstance(meta.get("conversions"), dict):
                meta["conversions"][ple_name] = ple.conversion
            else:
                meta["conversions"] = {ple_name: ple.conversion}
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
    print(f"DONE in {time.time()-t0:.1f}s -> {out} ({out.stat().st_size / (1<<30):.3f} GiB)")

    mf = ModelFile(str(out))
    for sec in ("meta", "gguf", "experts", "dflash2"):
        if sec in mf.sections:
            assert mf.verify(sec), f"{sec} SHA-256 verification failed!"
    print("VERIFIED: meta, gguf, experts, dflash2 SHA-256 checksums OK!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
