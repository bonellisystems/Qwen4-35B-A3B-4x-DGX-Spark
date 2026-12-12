#!/usr/bin/env python3
"""Wave 13 cubit SM121a post-ptxas SASS optimizer (Pass 3: Zero-Shift K-Loop Compaction).

Runs inside the nvcc->ptxas wrapper on every sm_121a cubin:
1. Disassembles with `cubit disassemble --frozen` (100% byte-exact roundtrip).
2. Applies verified, bit-exact Blackwell SM121a SASS passes:
   - Pass 3A (In-place stall tightening — preserves exact instruction offsets):
       * Lowers QMMA.SF / OMMA.SF / HMMA `:S15]` -> `:S{MMA_STALL:02d}]` (default 8)
       * Lowers BRA / BRA.U `:S15]` -> `:S{BRA_STALL:02d}]` (default 4)
       * Lowers post-MMA shadow-padding `WARPSYNC.ALL` / `LDS.128` / `MOV` `:S15]`
         (when immediately preceded by an MMA) -> `:S{MMA_STALL:02d}]`
   - Pass 3B (Zero-Shift K-Loop Compaction — deletes dead post-MMA NOPs and
     `k_moe_up_p_fp4` dead `PLOP3.LUT`s inside hot MMA K-loops, then pads
     `(K-1)` unreachable NOPs behind a single cold `BRA.U` right AFTER the
     K-loop exit latch so the epilogue, all CALL return PCs, all EXITs, and
     every positional EIATTR offset after the K-loop stay at their EXACT
     original byte addresses!).
3. Re-assembles with STRICT `cubit asm -t sm121a.json.gz -T <orig.cubin>`
   (NO `--allow-stale-metadata`!). If any kernel had a positional EIATTR site
   inside its compacted span, we automatically retry with compaction disabled
   for that kernel (falling back cleanly to Pass 3A in-place stalls) and
   re-verify strictly with `-T`.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

def _resolve_cubit() -> str:
    env_bin = os.environ.get("CUBIT_BIN", "").strip()
    if env_bin:
        return os.path.expanduser(env_bin)
    cands = []
    repo = os.environ.get("CUBIT_REPO", "").strip()
    if repo:
        rp = os.path.expanduser(repo)
        cands.extend([os.path.join(rp, "target", "release", "cubit"), os.path.join(rp, "cubit")])
    which_bin = shutil.which("cubit")
    if which_bin:
        cands.append(which_bin)
    cands.extend([
        os.path.expanduser("~/cubit/target/release/cubit"),
        os.path.expanduser("~/cubit/cubit"),
        os.path.expanduser("~/src/cubit/target/release/cubit"),
        os.path.expanduser("~/qwen4/cubit-tmp/cubit"),
    ])
    for c in cands:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return cands[0] if cands else "cubit"


def _resolve_table(cubit_bin: str) -> str:
    env_tbl = os.environ.get("CUBIT_SM121_TABLE", "").strip()
    if env_tbl:
        return os.path.expanduser(env_tbl)
    cands = []
    repo = os.environ.get("CUBIT_REPO", "").strip()
    if repo:
        cands.append(os.path.join(os.path.expanduser(repo), "tables", "sm121a.json.gz"))
    if cubit_bin and os.path.isfile(cubit_bin):
        bdir = os.path.dirname(os.path.realpath(cubit_bin))
        cands.extend([
            os.path.normpath(os.path.join(bdir, "..", "..", "tables", "sm121a.json.gz")),
            os.path.normpath(os.path.join(bdir, "..", "tables", "sm121a.json.gz")),
            os.path.join(bdir, "tables", "sm121a.json.gz"),
            os.path.join(bdir, "sm121a.json.gz"),
        ])
    cands.extend([
        os.path.expanduser("~/cubit/tables/sm121a.json.gz"),
        os.path.expanduser("~/src/cubit/tables/sm121a.json.gz"),
        os.path.expanduser("~/qwen4/cubit-tmp/sm121a.json.gz"),
    ])
    for c in cands:
        if os.path.isfile(c):
            return c
    return cands[0] if cands else os.path.expanduser("~/cubit/tables/sm121a.json.gz")


CUBIT = _resolve_cubit()
TABLE = _resolve_table(CUBIT)
MMA_STALL = int(os.environ.get("CUBIT_OPT_MMA_STALL", "8"))
HMMA_STALL = int(os.environ.get("CUBIT_OPT_HMMA_STALL", "15"))
IMMA_STALL = int(os.environ.get("CUBIT_OPT_IMMA_STALL", "15"))
BRA_STALL = int(os.environ.get("CUBIT_OPT_BRA_STALL", "4"))
STRIP_NOP = os.environ.get("CUBIT_OPT_STRIP_NOP", "1") == "1"
_hmma_nop_env = os.environ.get("CUBIT_OPT_HMMA_STRIP_NOP", "auto")
HMMA_STRIP_NOP = (STRIP_NOP and HMMA_STALL < 15) if _hmma_nop_env == "auto" else (_hmma_nop_env == "1")
_imma_nop_env = os.environ.get("CUBIT_OPT_IMMA_STRIP_NOP", "0")
IMMA_STRIP_NOP = (STRIP_NOP and IMMA_STALL < 15) if _imma_nop_env == "auto" else (_imma_nop_env == "1")
ELIM_PLOP3 = os.environ.get("CUBIT_OPT_ELIM_PLOP3", "0") == "1"
SHADOW_OPT = os.environ.get("CUBIT_OPT_SHADOW", "1") == "1"
_hmma_shd_env = os.environ.get("CUBIT_OPT_HMMA_SHADOW", "auto")
HMMA_SHADOW = (SHADOW_OPT and HMMA_STALL < 15) if _hmma_shd_env == "auto" else (_hmma_shd_env == "1")
_imma_shd_env = os.environ.get("CUBIT_OPT_IMMA_SHADOW", "0")
IMMA_SHADOW = (SHADOW_OPT and IMMA_STALL < 15) if _imma_shd_env == "auto" else (_imma_shd_env == "1")
OPT_FILTER = os.environ.get("CUBIT_OPT_FILTER", "")
SKIP_KERNELS = os.environ.get("CUBIT_OPT_SKIP_KERNELS", "")
PASS3C = os.environ.get("CUBIT_OPT_PASS3C", "0") == "1"

RE_MMA_FP = re.compile(r"\b(?:QMMA|OMMA)\.")
RE_HMMA = re.compile(r"\bHMMA\.")
RE_IMMA = re.compile(r"\bIMMA\.")
RE_MMA = RE_MMA_FP
RE_ANY_MMA = re.compile(r"\b(?:QMMA|OMMA|HMMA|IMMA)\.")
_shd_parts = ["QMMA", "OMMA"]
if HMMA_SHADOW:
    _shd_parts.append("HMMA")
if IMMA_SHADOW:
    _shd_parts.append("IMMA")
RE_SHD_MMA = re.compile(r"\b(?:" + "|".join(_shd_parts) + r")\.")
RE_NOP = re.compile(r"\]\s+NOP\s*;")
RE_BRA = re.compile(r"\bBRA(?:\.U)?\b")
RE_SHADOW_OP = re.compile(r"\]\s+(?:@!?U?P\d+\s+)?(?:WARPSYNC\.ALL|LDS\.128|MOV)\b")
RE_PLOP3_UP = re.compile(
    r"^\s*(?:L_[0-9a-fA-F]+:\s*)?\[B[^\]]+\]\s+PLOP3\.LUT\s+(P0|P6),\s*PT,\s*PT,\s*PT,\s*UP([2-5]),\s*0x80,\s*0x8\s*;"
)
RE_PRED_OMMA = re.compile(r"^(\s*(?:L_[0-9a-fA-F]+:\s*)?\[B[^\]]+\]\s+)@(P0|P6)\s+(OMMA\.SF\..*)$")
RE_LABEL = re.compile(r"^\s*(L_[0-9a-fA-F]+):")
RE_BACK_BRA = re.compile(r"\bBRA(?:\.U)?\b[^;]*\b(L_[0-9a-fA-F]+)\s*;")
RE_POS_SENSITIVE = re.compile(r"(?:\b(?:S2R\b[^;]*SR_CTAID|VOTEU|MBARRIER|SYNCS|CALL\.|LEPC|BRX|EXIT|RET)\b|__raw__)")


def is_insn_line(ln: str) -> bool:
    s = ln.strip()
    if not s or s.startswith(".") or s.startswith("//") or s.startswith("#"):
        return False
    return s.endswith(";")


def is_ctrl_flow_end(ln: str) -> bool:
    return bool(re.search(r"\b(?:BRA|BSSY|BSYNC|EXIT|RET|CALL|BRX)\b", ln))


def def_pred(ln: str, preg: str) -> bool:
    m = re.search(r"\]\s+(?:@!?U?P\d+\s+)?([A-Z0-9_.]+)\s+([^;]+);", ln)
    if not m:
        return False
    op, args = m.group(1), m.group(2)
    if op in ("PLOP3.LUT", "ISETP", "FSETP", "LOP3.LUT", "SHFL.IDX", "SHFL.BFLY", "R2P") or op.startswith(("ISETP.", "FSETP.", "DSETP.", "IADD3", "LEA")):
        toks = [t.strip() for t in args.split(",")]
        for t in toks[:3]:
            if t == preg:
                return True
    return False


def parse_cgsites(klines):
    sites = set()
    for ln in klines:
        s = ln.strip()
        if s.startswith(".merc_cgsites "):
            for tok in s.split()[1:]:
                sites.add(int(tok.split(":")[0], 16))
        elif s.startswith(".merc_syncwarp "):
            for tok in s.split()[1:]:
                sites.add(int(tok, 16))
    return sites


def find_safe_pad_slot(klines, orig_addr, label_idx, first_del, last_del, cgsites):
    """Find the best instruction index >= last_del to insert `BRA.U L_pad; NOP*(K-1)`.
    Prefer immediately after the K-loop's backward branch (so the cold BRA.U executes
    only ONCE per CTA outside the K-loop!), while ensuring ZERO positional EIATTR sites
    or CALL/EXIT/S2R/VOTEU/WARPSYNC/MBARRIER sit in [first_del, pad_slot).
    """
    n = len(klines)
    # Find the earliest backward branch at or after last_del (the K-loop exit latch)
    # Actually find the outermost K-loop latch that loops back to <= first_del, or fall back to last_del+1
    candidates = []
    for i in range(last_del, n):
        ln = klines[i]
        m = RE_BACK_BRA.search(ln)
        if m:
            tgt = m.group(1)
            if tgt in label_idx and label_idx[tgt] <= first_del:
                # Found a loop-back branch enclosing [first_del, last_del]!
                # Insert right after i (i.e. before i+1)
                if i + 1 < n and is_insn_line(klines[i + 1]):
                    candidates.append(i + 1)
    # Try outermost enclosing loop latch first, then inner, then right after last_del+1
    # Check each candidate for zero position-sensitive instructions in [first_del, slot)
    for slot in reversed(candidates):
        ok = True
        for j in range(first_del, slot):
            if orig_addr.get(j, -1) in cgsites:
                ok = False
                break
            if RE_POS_SENSITIVE.search(klines[j]):
                ok = False
                break
        if ok:
            return slot
    return None


def optimize_kernel(klines, allow_compact=True, pad_counter=None):
    name = klines[0].strip()
    filters = [f.strip() for f in OPT_FILTER.split(",") if f.strip()]
    if filters and not any(f in name for f in filters):
        return klines, 0, 0, 0, 0, 0, 0
    skips = [f.strip() for f in SKIP_KERNELS.split(",") if f.strip()]
    if skips and any(f in name for f in skips):
        return klines, 0, 0, 0, 0, 0, 0

    cgsites = parse_cgsites(klines)
    orig_addr = {}
    label_idx = {}
    pc = 0
    for i, ln in enumerate(klines):
        lm = RE_LABEL.match(ln)
        if lm:
            label_idx[lm.group(1)] = i
        if is_insn_line(ln):
            orig_addr[i] = pc
            pc += 0x10

    n = len(klines)
    # Identify candidate deletions (Pass 3B: dead PLOP3 in k_moe_up_p_fp4 + dead post-MMA NOPs)
    kill_plop3 = set()
    unpred_omma = set()
    promote_prev_mma = set()
    kill_nop = set()

    if allow_compact:
        if ELIM_PLOP3 and "k_moe_up_p_fp4" in name:
            for i in range(n):
                m = RE_PLOP3_UP.match(klines[i])
                if not m or RE_LABEL.match(klines[i]):
                    continue
                if orig_addr.get(i, -1) in cgsites:
                    continue
                preg = m.group(1)
                consumers = []
                safe = True
                redefined = False
                for j in range(i + 1, n):
                    ln = klines[j]
                    if RE_LABEL.match(ln):
                        safe = False
                        break
                    uses_preg = bool(re.search(rf"\b{preg}\b", ln))
                    defines_preg = def_pred(ln, preg)
                    if uses_preg:
                        pm = RE_PRED_OMMA.match(ln)
                        if pm and pm.group(2) == preg and not defines_preg:
                            consumers.append(j)
                        elif defines_preg:
                            if re.search(rf"@!?{preg}\b", ln):
                                safe = False
                                break
                            am = re.search(r"\]\s+(?:@!?U?P\d+\s+)?[A-Z0-9_.]+\s+([^;]+);", ln)
                            rhs = am.group(1).split(",")[2:] if am else []
                            if any(re.search(rf"\b{preg}\b", t) for t in rhs):
                                safe = False
                                break
                            redefined = True
                            break
                        else:
                            safe = False
                            break
                    if is_ctrl_flow_end(ln):
                        safe = False
                        break
                if safe and redefined and len(consumers) > 0:
                    kill_plop3.add(i)
                    for c in consumers:
                        unpred_omma.add(c)
                    if i > 0 and RE_MMA.search(klines[i - 1]):
                        promote_prev_mma.add(i - 1)

        if STRIP_NOP:
            for i in range(1, n):
                if i in kill_plop3:
                    continue
                if RE_NOP.search(klines[i]) and not RE_LABEL.match(klines[i]):
                    if orig_addr.get(i, -1) not in cgsites and (RE_MMA_FP.search(klines[i - 1]) or (HMMA_STRIP_NOP and RE_HMMA.search(klines[i - 1])) or (IMMA_STRIP_NOP and RE_IMMA.search(klines[i - 1]))):
                        kill_nop.add(i)

    all_kills = kill_plop3 | kill_nop
    pad_slot = None
    if len(all_kills) >= 3:
        # Restrict kills to the clean contiguous K-loop region if needed:
        # Try full span first; if blocked by a position-sensitive insn, find the largest
        # clean sub-span inside a K-loop (between position-sensitive insns)
        first_del, last_del = min(all_kills), max(all_kills)
        pad_slot = find_safe_pad_slot(klines, orig_addr, label_idx, first_del, last_del, cgsites)
        if pad_slot is None:
            # Try filtering kills to ONLY those strictly inside the first clean enclosing K-loop
            # (e.g. skip prologue/epilogue NOPs outside the main K-loop)
            best_kills = set()
            best_slot = None
            for i in range(n):
                m = RE_BACK_BRA.search(klines[i])
                if not m:
                    continue
                tgt = m.group(1)
                if tgt not in label_idx or label_idx[tgt] >= i:
                    continue
                lstart = label_idx[tgt]
                if i + 1 >= n or not is_insn_line(klines[i + 1]):
                    continue
                slot = i + 1
                # Collect kills inside [lstart, i] that have no pos-sensitive insns from kill..slot
                sub_kills = [k for k in all_kills if lstart <= k < i]
                if len(sub_kills) < 3:
                    continue
                # Find earliest k0 such that [k0, slot) has zero pos-sensitive insns or cgsites
                blocked = -1
                for j in range(lstart, slot):
                    if orig_addr.get(j, -1) in cgsites or RE_POS_SENSITIVE.search(klines[j]):
                        blocked = j
                clean_kills = {k for k in sub_kills if k > blocked}
                if len(clean_kills) > len(best_kills):
                    best_kills = clean_kills
                    best_slot = slot
            if len(best_kills) >= 3 and best_slot is not None:
                # Re-sync kill_plop3 / unpred_omma / promote_prev_mma if any plop3 dropped
                dropped_plop = kill_plop3 - best_kills
                if dropped_plop:
                    # Simple conservative rule: only keep plop3 if ALL plop3s survived; else drop plop3
                    kill_plop3 = set()
                    unpred_omma = set()
                    promote_prev_mma = set()
                    best_kills = best_kills & kill_nop
                if len(best_kills) >= 3:
                    kill_nop = best_kills & kill_nop
                    kill_plop3 = best_kills & kill_plop3
                    all_kills = kill_nop | kill_plop3
                    pad_slot = best_slot
                else:
                    all_kills = kill_nop = kill_plop3 = unpred_omma = promote_prev_mma = set()
            else:
                all_kills = kill_nop = kill_plop3 = unpred_omma = promote_prev_mma = set()
    else:
        all_kills = kill_nop = kill_plop3 = unpred_omma = promote_prev_mma = set()

    out = []
    changed_mma = changed_bra = changed_shadow = 0
    stripped_nop = len(kill_nop)
    changed_plop3 = len(kill_plop3)

    for i, ln in enumerate(klines):
        if pad_slot is not None and i == pad_slot:
            # Insert `BRA.U L_pad` + (len(all_kills) - 1) unreachable NOPs BEFORE line `i`
            lm = RE_LABEL.match(ln)
            if lm:
                pad_lbl = lm.group(1)
            else:
                pid = pad_counter[0]
                pad_counter[0] += 1
                pad_lbl = f"L_w13pad_{pid}"
                ln = f"{pad_lbl}:  {ln.lstrip()}"
            out.append(f"    [B------:R-:W-:Y:S05] BRA.U {pad_lbl} ;\n")
            for _ in range(len(all_kills) - 1):
                out.append("    [B------:R-:W-:-:S00] NOP ;\n")

        if i in all_kills:
            continue

        if i in unpred_omma:
            pm = RE_PRED_OMMA.match(ln)
            if pm:
                ln = f"{pm.group(1)}{pm.group(3)}\n"
        if i in promote_prev_mma:
            ln = re.sub(r":[Y-]:S0[1-7]\]", f":-:S{MMA_STALL:02d}]", ln, count=1)

        # Pass 3A / v5: SM120 MMA + register-aware sandwiched-ALU stall tightening (strict -T)
        RE_STALL_ANY = re.compile(r":S(\d\d)\]")
        RE_STALL_HI = re.compile(r":S(1[0-5]|09)\]")
        RE_SAFE_SHD = re.compile(r"\]\s+(?:@!?U?P\d+\s+)?(?:WARPSYNC\.ALL|LDS(?:\.\S+)?|LDSM\.\S+|MOV|IMAD(?:\.\S+)?|IADD3(?:\.\S+)?|SHF(?:\.\S+)?|LOP3(?:\.\S+)?|PRMT|LEA(?:\.\S+)?|HMUL2|F2FP(?:\.\S+)?|FADD|FMUL|FFMA|SEL|U?MOV|UIADD3|ULOP3|USHF|ULEA|UIMAD)\b")
        RE_PURE_ALU = re.compile(r":W-:[^\]]+\]\s+(?:MOV|SHF(?:\.\S+)?|IADD3(?:\.\S+)?|LOP3(?:\.\S+)?|LEA(?:\.\S+)?|PRMT|UMOV|UIADD3|ULOP3)\s+(U?R\d+)\b")
        m_hi = RE_STALL_HI.search(ln)
        m_st = RE_STALL_ANY.search(ln)
        cur_st = int(m_st.group(1)) if m_st else 0
        nxt = klines[i + 1] if i + 1 < n else ""
        _is_fp_mma = bool(RE_MMA_FP.search(ln))
        _is_hmma = bool(RE_HMMA.search(ln)) and HMMA_STALL < 15
        _is_imma = bool(RE_IMMA.search(ln)) and IMMA_STALL < 15
        _re_shd_mma = RE_SHD_MMA
        if (_is_fp_mma and cur_st > MMA_STALL) or (_is_hmma and cur_st > HMMA_STALL) or (_is_imma and cur_st > IMMA_STALL):
            _tgt_st = IMMA_STALL if _is_imma else (HMMA_STALL if _is_hmma else MMA_STALL)
            _re_next_mma = RE_ANY_MMA if (_is_imma or _is_hmma) else RE_MMA_FP
            if RE_NOP.search(nxt) or _re_next_mma.search(nxt) or RE_SAFE_SHD.search(nxt):
                # Only lower below 8 when next is also an MMA with a different accumulator register
                allow = (cur_st >= 9) or (_tgt_st < 8 and _re_next_mma.search(nxt))
                if allow and (_is_imma or _is_hmma):
                    # On sm_121a, IMMA (~26 cycles) and HMMA (~29 cycles) write-back latency to a dependent
                    # consumer/branch requires guarding D..D+3 for at least min_lat cycles across the next 8 insns.
                    min_lat = 29 if _is_hmma else 26
                    dm = re.search(r"\b(?:IMMA|HMMA)\.[^\s]+\s+R(\d+)\b", ln)
                    if not dm:
                        allow = False
                    else:
                        d0 = int(dm.group(1))
                        dregs = {f"R{d0 + k}" for k in range(4)}
                        dpat = re.compile(r"\b(?:" + "|".join(dregs) + r")\b")
                        cum = _tgt_st
                        j = i + 1
                        while j < n and cum < min_lat:
                            if j in all_kills:
                                j += 1
                                continue
                            lj = klines[j]
                            if not is_insn_line(lj):
                                allow = False
                                break
                            if dpat.search(lj) or is_ctrl_flow_end(lj):
                                allow = False
                                break
                            jm = RE_STALL_ANY.search(lj)
                            jst = int(jm.group(1)) if jm else 1
                            if RE_IMMA.search(lj) and jst > IMMA_STALL:
                                jst = IMMA_STALL
                            elif RE_HMMA.search(lj) and jst > HMMA_STALL:
                                jst = HMMA_STALL
                            elif RE_MMA_FP.search(lj) and jst > MMA_STALL:
                                jst = MMA_STALL
                            elif ":S15]" in lj and RE_BRA.search(lj):
                                jst = BRA_STALL
                            elif SHADOW_OPT and (RE_SAFE_SHD.search(lj) or RE_PURE_ALU.search(lj)) and jst > 2:
                                jst = 2
                            cum += jst
                            j += 1
                        if cum < min_lat:
                            allow = False
                if allow:
                    ln = RE_STALL_ANY.sub(f":S{_tgt_st:02d}]", ln, count=1)
                    changed_mma += 1
        elif SHADOW_OPT and RE_PURE_ALU.search(ln) and cur_st >= 5 and _re_shd_mma.search(nxt) and i > 0:
            # Check if preceding MMA (at i-1, or i-2 followed by LDSM/LDS at i-1) already satisfied >=7 cycles
            prev = klines[i - 1]
            pm = RE_STALL_ANY.search(prev)
            p_st = int(pm.group(1)) if pm else 0
            mma_sat = (_re_shd_mma.search(prev) and p_st >= 7)
            if not mma_sat and i >= 2 and re.search(r"\]\s+LDSM?\.", prev):
                p2 = klines[i - 2]
                p2m = RE_STALL_ANY.search(p2)
                p2_st = int(p2m.group(1)) if p2m else 0
                if _re_shd_mma.search(p2) and (p2_st + p_st >= 7):
                    mma_sat = True
            if mma_sat:
                dst_reg = RE_PURE_ALU.search(ln).group(1)
                if not re.search(rf"\b{dst_reg}\b", nxt):
                    ln = RE_STALL_ANY.sub(":S02]", ln, count=1)
                    changed_shadow += 1
        elif SHADOW_OPT and m_hi and RE_SAFE_SHD.search(ln) and i > 0:
            prev = klines[i - 1]
            if _re_shd_mma.search(prev) and (_re_shd_mma.search(nxt) or RE_NOP.search(nxt)):
                ln = RE_STALL_HI.sub(":S07]", ln, count=1)
                changed_shadow += 1
        elif ":S15]" in ln and RE_BRA.search(ln):
            ln = ln.replace(":S15]", f":S{BRA_STALL:02d}]", 1)
            changed_bra += 1

        out.append(ln)

    # Post-pass exact safety check for IMMA (26-cycle) and HMMA (29-cycle) RAW/ctrl windows:
    # Ensure NO instruction lowering inside `out` (direct or indirect via a later IMMA/BRA/shadow op)
    # reduces an IMMA/HMMA's forward distance below min(min_lat, orig_cum) or < min_lat.
    if changed_mma or changed_bra or changed_shadow:
        RE_MMA_DEF = re.compile(r"\b(IMMA|HMMA)\.[^\s]+\s+R(\d+)\b")
        RE_ST_CHK = re.compile(r":S(\d\d)\]")
        # Map surviving lines in `out` back to original stall before Pass 3A
        # Note: Pass 3A only changes `:Sxx]`; Pass 3B inserts `pad_slot` and deletes `all_kills`.
        # Reconstruct original stalls aligned with `out`:
        orig_stalls = {}
        if pad_slot is None and not all_kills:
            for idx_o, o_ln in enumerate(out):
                if idx_o < len(klines):
                    sm0 = RE_ST_CHK.search(klines[idx_o])
                    if sm0:
                        orig_stalls[idx_o] = int(sm0.group(1))
        else:
            # Map non-inserted lines via sequence walk
            ki = 0
            for idx_o, o_ln in enumerate(out):
                if pad_slot is not None and idx_o >= pad_slot and idx_o < pad_slot + len(all_kills):
                    continue
                while ki in all_kills:
                    ki += 1
                if ki < len(klines):
                    sm0 = RE_ST_CHK.search(klines[ki])
                    if sm0:
                        orig_stalls[idx_o] = int(sm0.group(1))
                    ki += 1

        def line_stall(line):
            m_s = RE_ST_CHK.search(line)
            return int(m_s.group(1)) if m_s else 1

        # Iteratively revert any lowered stall that reduces an IMMA/HMMA forward window below min(min_lat, orig_cum)
        for _ in range(8):
            reverted = 0
            for idx_o, o_ln in enumerate(out):
                if not is_insn_line(o_ln):
                    continue
                dm = RE_MMA_DEF.search(o_ln)
                if not dm:
                    continue
                kind = dm.group(1)
                if kind == "IMMA" and IMMA_STALL >= 15:
                    continue
                if kind == "HMMA" and HMMA_STALL >= 15:
                    continue
                min_lat = 29 if kind == "HMMA" else 26
                d0 = int(dm.group(2))
                dpat = re.compile(r"\b(?:" + "|".join(f"R{d0 + k}" for k in range(4)) + r")\b")
                cum = line_stall(o_ln)
                cum_orig = orig_stalls.get(idx_o, cum)
                j = idx_o + 1
                lowered_in_win = []
                if idx_o in orig_stalls and line_stall(o_ln) < orig_stalls[idx_o]:
                    lowered_in_win.append(idx_o)
                while j < len(out) and cum < min_lat:
                    lj = out[j]
                    if not is_insn_line(lj) or dpat.search(lj) or is_ctrl_flow_end(lj):
                        break
                    sj = line_stall(lj)
                    osj = orig_stalls.get(j, sj)
                    if sj < osj:
                        lowered_in_win.append(j)
                    cum += sj
                    cum_orig += osj
                    j += 1
                req = min(min_lat, cum_orig)
                if cum < req and lowered_in_win:
                    # Revert lowered stalls in this window back to original stalls (starting from latest)
                    for ridx in reversed(lowered_in_win):
                        if cum >= req:
                            break
                        cur_s = line_stall(out[ridx])
                        orig_s = orig_stalls[ridx]
                        if cur_s < orig_s:
                            out[ridx] = RE_ST_CHK.sub(f":S{orig_s:02d}]", out[ridx], count=1)
                            cum += (orig_s - cur_s)
                            reverted += 1
            if reverted == 0:
                break

    # Pass 3C (strictly opt-in, default 0): local zero-shift (NOP:S01, pure-ALU:S01) interleaving
    changed_p3c = 0
    if PASS3C and allow_compact and pad_slot is None and not all_kills:
        RE_P3C_NOP = re.compile(r"^\s*\[B------:R-:W-:-:S01\]\s+NOP\s*;")
        RE_P3C_ALU = re.compile(r"^\s*\[B------:R-:W-:-:S01\]\s+(?:IADD3|IMAD|LEA|LOP3)(?:\.\S+)?\s+[^;]+;")
        RE_REGS = re.compile(r"\b(?:UR|R|UP|P)\d+\b")
        # Compute instruction byte offsets in `out` to protect cgsites
        out_pc = {}
        opc = 0
        for idx_o, o_ln in enumerate(out):
            if is_insn_line(o_ln):
                out_pc[idx_o] = opc
                opc += 0x10
        i_p = 1
        while i_p + 1 < len(out):
            l_prev, l_nop, l_alu = out[i_p - 1], out[i_p], out[i_p + 1]
            if (
                is_insn_line(l_prev)
                and RE_P3C_NOP.match(l_nop)
                and RE_P3C_ALU.match(l_alu)
                and ".reuse" not in l_alu
                and not RE_LABEL.match(l_nop)
                and not RE_LABEL.match(l_alu)
                and not RE_POS_SENSITIVE.search(l_alu)
                and out_pc.get(i_p, -1) not in cgsites
                and out_pc.get(i_p + 1, -1) not in cgsites
            ):
                r_prev = set(RE_REGS.findall(l_prev))
                r_alu = set(RE_REGS.findall(l_alu))
                if r_prev.isdisjoint(r_alu):
                    out[i_p], out[i_p + 1] = l_alu, l_nop
                    changed_p3c += 1
                    i_p += 2
                    continue
            i_p += 1

    return out, changed_mma, changed_bra, changed_shadow, stripped_nop, changed_plop3, changed_p3c


def optimize_sass(lines, skip_compact_kernels=None):
    skip_compact_kernels = skip_compact_kernels or set()
    out = []
    cur = []
    tot_mma = tot_bra = tot_shd = tot_nop = tot_plop = tot_p3c = 0
    pad_counter = [0]

    def flush():
        nonlocal tot_mma, tot_bra, tot_shd, tot_nop, tot_plop, tot_p3c
        if not cur:
            return
        if cur[0].startswith(".entry "):
            kname = cur[0].strip().split()[1]
            allow_c = kname not in skip_compact_kernels
            opt, cm, cb, cs, sn, cp, c3 = optimize_kernel(cur, allow_compact=allow_c, pad_counter=pad_counter)
            out.extend(opt)
            tot_mma += cm
            tot_bra += cb
            tot_shd += cs
            tot_nop += sn
            tot_plop += cp
            tot_p3c += c3
        else:
            out.extend(cur)

    for ln in lines:
        if ln.startswith(".entry "):
            flush()
            cur = [ln]
        else:
            cur.append(ln)
    flush()
    return out, tot_mma, tot_bra, tot_shd, tot_nop, tot_plop, tot_p3c


def main():
    if len(sys.argv) < 2:
        return 0
    cubin = sys.argv[1]
    if not os.path.isfile(cubin) or os.path.getsize(cubin) < 1024:
        return 0
    if not (os.path.isfile(CUBIT) and os.access(CUBIT, os.X_OK)):
        sys.stderr.write(f"[cubit-opt] WARN: cubit binary not found at {CUBIT}; set CUBIT_BIN or CUBIT_REPO (keeping stock ptxas cubin)\n")
        return 0
    if not os.path.isfile(TABLE):
        sys.stderr.write(f"[cubit-opt] WARN: sm121a ISA table not found at {TABLE}; set CUBIT_SM121_TABLE or CUBIT_REPO (keeping stock ptxas cubin)\n")
        return 0

    with tempfile.TemporaryDirectory(prefix="cubit_opt_") as td:
        sass_in = os.path.join(td, "in.sass")
        sass_out = os.path.join(td, "out.sass")
        cubin_out = os.path.join(td, "out.cubin")

        r = subprocess.run(
            [CUBIT, "disassemble", "-t", TABLE, "--frozen", cubin, "-o", sass_in],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        if r.returncode != 0 or not os.path.isfile(sass_in):
            return 0

        with open(sass_in, "r") as f:
            lines = f.readlines()

        skip_compact = set()
        for attempt in range(4):
            new_lines, cm, cb, cs, sn, cp, c3 = optimize_sass(lines, skip_compact)
            if cm == 0 and cb == 0 and cs == 0 and sn == 0 and cp == 0 and c3 == 0:
                return 0
            with open(sass_out, "w") as f:
                f.writelines(new_lines)
            # STRICT -T rebuild (NO --allow-stale-metadata! cubit verifies 100% of positional EIATTR!)
            cmd = [CUBIT, "asm", "-t", TABLE, "-T", cubin, sass_out, "-o", cubin_out]
            r2 = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            if r2.returncode == 0 and os.path.isfile(cubin_out):
                shutil.copyfile(cubin_out, cubin)
                sys.stderr.write(
                    f"[cubit-opt] {os.path.basename(cubin)}: mma={cm} bra={cb} shd={cs} nop={sn} plop3={cp}" + (f" p3c={c3}" if c3 else "") + " -> OK (strict -T)\n"
                )
                return 0
            # Parse any offending kernel names from stale-metadata refusal and retry without compacting those
            bad = set(re.findall(r"(?im)^error:\s+([^:\s]+):", r2.stderr)) if "EIATTR_" in r2.stderr else set()
            if bad and attempt < 3:
                skip_compact |= bad
                continue
            if "the .param declarations do not match" in r2.stderr:
                sys.stderr.write(
                    f"[cubit-opt] {os.path.basename(cubin)}: skipped (cubit --frozen .param >10KB limit)\n"
                )
                return 0
            sys.stderr.write(
                f"[cubit-opt] {os.path.basename(cubin)}: fallback to stock ptxas (rc={r2.returncode}: {r2.stderr.strip()[-180:]})\n"
            )
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
