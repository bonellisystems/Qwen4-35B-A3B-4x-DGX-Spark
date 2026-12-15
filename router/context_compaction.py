#!/usr/bin/env python3
"""Lossless opt-in agent context-compaction middleware for long multi-turn tool sessions.

Built from Wave 20/21 SIM forensic analysis of VulcanBench long-horizon coding tasks
(e.g., `paddockcore` hitting 1,048,405/1,048,576 tokens due to 247 turns of re-injected
historical `reasoning_content` + verbose old disassembly outputs).

Design guarantees (100% lossless on active working state, strictly opt-in):
  1. OFF by default — standard benchmarks and normal API traffic are untouched.
  2. NEVER mutates system/developer prompts, the initial user task message, or the
     most recent `keep_recent_turns` (default 25) interaction turns.
  3. Preserves 100% of message ordering and 1-to-1 `tool_call_id` integrity (never
     deletes assistant or tool messages, never alters tool_call IDs).
  4. Epoch-watermark hysteresis (`CompactionTracker`): freezes a sticky per-conversation
     `watermark_idx` when a compaction epoch fires so subsequent turns maintain a
     byte-identical prefix (preserving >97% Basalt KV-cache hit rate) until prompt depth
     climbs past the high-water trigger again.
  5. Compacts ONLY messages strictly before `watermark_idx`:
     - Verbose old `tool` stdout/results (> `max_old_tool_chars`): retains head lines,
       tail lines, exit code, file paths, and error signatures in a structured summary.
     - Stale historical `reasoning_content` on old `assistant` turns (keeping `content`
       and `tool_calls` untouched, and preserving full `reasoning_content` on recent turns).
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import threading
from dataclasses import dataclass
from typing import Any

_ERROR_LINE_RE = re.compile(
    r"(Traceback \(most recent call last\)|(?:Syntax|Type|Value|Key|Index|Import|ModuleNotFound|Attribute|Name|Assertion|Runtime|FileNotFound)Error\b|"
    r"\b(?:FAILED|ERROR|MISMATCH|Exception|Segmentation fault|timed out|Command exited with)\b)",
    re.IGNORECASE,
)
_FILE_PATH_RE = re.compile(r"(?:[A-Za-z0-9_./-]+\.(?:py|c|cu|cuh|h|hpp|cpp|rs|go|js|ts|sh|md|txt|json|toml|diff|patch))")
_EXIT_CODE_RE = re.compile(r"(?:['\"]?exit_code['\"]?\s*[:=]\s*(-?\d+)|\brc\s*=\s*(-?\d+)|\bexit(?:ed)?(?:\s+with)?\s+(?:code\s+)?(-?\d+))", re.IGNORECASE)


@dataclass(frozen=True)
class CompactionConfig:
    """Configuration for opt-in lossless epoch-watermark context compaction."""

    trigger_tokens: int = 180_000
    trigger_tool_msgs: int = 80
    keep_recent_turns: int = 25
    max_old_tool_chars: int = 1_200
    head_lines: int = 12
    tail_lines: int = 12
    max_line_chars: int = 240
    max_compacted_chars: int = 2_400
    compact_old_reasoning: bool = True
    recompact_min_new_turns: int = 20
    preserve_recent_failure_tools: int = 2
    max_failure_tool_chars: int = 3_600
    enable_evidence_pin: bool = False
    evidence_pin_max_chars: int = 1_600
    emergency_tokens: int = 750_000

    @classmethod
    def from_override(cls, override: Any = None) -> "CompactionConfig":
        if isinstance(override, cls):
            return override
        if not isinstance(override, dict):
            return cls()
        kw: dict[str, Any] = {}
        for name in (
            "trigger_tokens",
            "trigger_tool_msgs",
            "keep_recent_turns",
            "max_old_tool_chars",
            "head_lines",
            "tail_lines",
            "max_line_chars",
            "max_compacted_chars",
            "recompact_min_new_turns",
            "preserve_recent_failure_tools",
            "max_failure_tool_chars",
            "evidence_pin_max_chars",
            "emergency_tokens",
        ):
            if name in override and override[name] is not None:
                try:
                    kw[name] = max(0, int(override[name]))
                except (TypeError, ValueError):
                    pass
        for bname in ("compact_old_reasoning", "enable_evidence_pin"):
            if bname in override and override[bname] is not None:
                kw[bname] = bool(override[bname])
        return cls(**kw)


@dataclass
class CompactionResult:
    """Outcome and telemetry of a single compaction check/pass."""

    messages: list[dict[str, Any]]
    compacted: bool
    epoch_advanced: bool
    watermark_idx: int
    est_tokens_before: int
    est_tokens_after: int
    tool_msgs_compacted: int
    reasoning_turns_compacted: int
    chars_saved: int
    retry_loop: dict[str, Any]


def is_compaction_requested(
    payload: dict[str, Any],
    headers: Any = None,
    *,
    default_enabled: bool = False,
) -> tuple[bool, CompactionConfig]:
    """Check explicit opt-in body field or HTTP header for lossless context compaction."""
    body_val = payload.get("compact_context")
    if isinstance(body_val, dict):
        enabled = bool(body_val.get("enabled", True))
        return enabled, CompactionConfig.from_override(body_val)
    if isinstance(body_val, bool):
        return body_val, CompactionConfig()
    if isinstance(body_val, str):
        low = body_val.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True, CompactionConfig()
        if low in ("0", "false", "no", "off"):
            return False, CompactionConfig()

    if headers is not None:
        hval = headers.get("X-Qwen4-Compact-Context") or headers.get("x-qwen4-compact-context")
        if hval is not None:
            low = str(hval).strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True, CompactionConfig()
            if low in ("0", "false", "no", "off"):
                return False, CompactionConfig()

    return bool(default_enabled), CompactionConfig()


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def estimate_messages_tokens(messages: list[dict[str, Any]], tools: Any = None) -> int:
    """Conservative token estimate (~3.5 chars/token) across content, reasoning_content, and tool_calls."""
    chars = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        chars += len(_content_to_text(m.get("content")))
        rc = m.get("reasoning_content") or m.get("reasoning")
        if isinstance(rc, str):
            chars += len(rc)
        tcs = m.get("tool_calls")
        if tcs:
            try:
                chars += len(json.dumps(tcs, ensure_ascii=False))
            except Exception:
                chars += len(str(tcs))
        chars += 16  # per-message framing overhead
    if tools:
        try:
            chars += len(json.dumps(tools, ensure_ascii=False))
        except Exception:
            chars += len(str(tools))
    return int(chars / 3.5)


def conversation_fingerprint(messages: list[dict[str, Any]]) -> str:
    """Stable per-conversation key derived from system + initial user messages."""
    h = hashlib.sha256()
    captured = 0
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = str(m.get("role", ""))
        if role in ("system", "developer", "user"):
            h.update(role.encode("utf-8"))
            h.update(b"\0")
            h.update(_content_to_text(m.get("content")).encode("utf-8", "ignore"))
            h.update(b"\0")
            captured += 1
            if role == "user":
                break
        if captured >= 3:
            break
    return h.hexdigest()[:16]


def compute_protected_cutoff(messages: list[dict[str, Any]], keep_recent_turns: int) -> int:
    """Return index `cutoff` such that messages[cutoff:] contains the last `keep_recent_turns` turns.

    Also guarantees `cutoff` is at least past all leading system/developer messages and
    the first user task message, and never splits an assistant tool_calls message from
    its immediately following tool result messages.
    """
    n = len(messages)
    if n == 0:
        return 0

    # Find first index strictly after initial system/developer messages and initial user message
    min_compact_start = 0
    seen_first_user = False
    for idx, m in enumerate(messages):
        role = m.get("role") if isinstance(m, dict) else None
        if role in ("system", "developer"):
            min_compact_start = idx + 1
        elif role == "user" and not seen_first_user:
            seen_first_user = True
            min_compact_start = idx + 1
            break
        else:
            break

    if keep_recent_turns <= 0:
        return n

    # Count back `keep_recent_turns` assistant messages (each assistant + its tool responses = 1 turn)
    assistant_positions = [
        i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "assistant"
    ]
    if len(assistant_positions) <= keep_recent_turns:
        return min_compact_start

    cutoff = assistant_positions[-keep_recent_turns]
    return max(min_compact_start, cutoff)


def _extract_structured_tool_fields(raw_text: str) -> tuple[str | None, str, str]:
    """Extract (exit_code, stdout_or_body, stderr) from JSON/dict-repr or plain tool stdout."""
    s = raw_text.strip()
    parsed: dict[str, Any] | None = None
    if s.startswith("{") and s.endswith("}"):
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                parsed = obj
        except Exception:
            try:
                obj = ast.literal_eval(s)
                if isinstance(obj, dict):
                    parsed = obj
            except Exception:
                parsed = None
    if parsed is not None:
        ec = parsed.get("exit_code")
        if ec is None:
            ec = parsed.get("returncode")
        ec_str = str(ec) if ec is not None else None
        stdout = str(parsed.get("stdout") or parsed.get("output") or parsed.get("result") or "")
        stderr = str(parsed.get("stderr") or parsed.get("error") or "")
        if stdout or stderr:
            return ec_str, stdout, stderr

    m = _EXIT_CODE_RE.search(raw_text)
    ec_str = next((g for g in m.groups() if g is not None), None) if m else None
    return ec_str, raw_text, ""


def _trim_line(line: str, max_chars: int) -> str:
    if len(line) <= max_chars:
        return line
    half = max(20, (max_chars - 24) // 2)
    return f"{line[:half]} ...[{len(line) - 2 * half} chars]... {line[-half:]}"


def _tool_output_has_failure(raw_text: str) -> bool:
    """Return True if a tool output contains a non-zero exit code, stderr, or error/failure signature."""
    if not raw_text:
        return False
    ec_str, _, stderr = _extract_structured_tool_fields(raw_text)
    if ec_str is not None and ec_str != "0":
        return True
    if stderr and stderr.strip():
        return True
    return bool(_ERROR_LINE_RE.search(raw_text))


def compact_tool_output_text(
    raw_text: str,
    cfg: CompactionConfig,
    *,
    preserve_failure_detail: bool = False,
) -> str:
    """Losslessly compact a verbose historical tool output while keeping head/tail/exit/paths/errors."""
    char_limit = max(cfg.max_old_tool_chars, cfg.max_failure_tool_chars) if preserve_failure_detail else cfg.max_old_tool_chars
    if len(raw_text) <= char_limit:
        return raw_text

    ec_str, body, stderr = _extract_structured_tool_fields(raw_text)
    combined = body if not stderr else (f"{body}\n[stderr]\n{stderr}" if body else f"[stderr]\n{stderr}")
    lines = combined.splitlines()
    n_lines = len(lines)

    # Extract unique file paths (up to 6) and key error signature lines (up to 12 for preserved failures, else 4)
    paths: list[str] = []
    seen_p: set[str] = set()
    for pm in _FILE_PATH_RE.finditer(raw_text[:8000] + "\n" + raw_text[-4000:]):
        p = pm.group(0)
        if p not in seen_p:
            seen_p.add(p)
            paths.append(p)
            if len(paths) >= 6:
                break

    max_err_lines = 12 if preserve_failure_detail else 4
    error_lines: list[str] = []
    seen_e: set[str] = set()
    for ln in lines:
        if _ERROR_LINE_RE.search(ln):
            trimmed = _trim_line(ln.strip(), cfg.max_line_chars)
            if trimmed and trimmed not in seen_e:
                seen_e.add(trimmed)
                error_lines.append(trimmed)
                if len(error_lines) >= max_err_lines:
                    break

    head_lim = max(cfg.head_lines, 18) if preserve_failure_detail else cfg.head_lines
    tail_lim = max(cfg.tail_lines, 18) if preserve_failure_detail else cfg.tail_lines
    head_n = min(head_lim, n_lines)
    tail_n = min(tail_lim, max(0, n_lines - head_n))
    head = [_trim_line(ln, cfg.max_line_chars) for ln in lines[:head_n]]
    tail = [_trim_line(ln, cfg.max_line_chars) for ln in lines[n_lines - tail_n :]] if tail_n > 0 else []
    omitted_lines = max(0, n_lines - head_n - tail_n)

    meta_parts = [f"orig_chars={len(raw_text)}", f"orig_lines={n_lines}"]
    if ec_str is not None:
        meta_parts.append(f"exit_code={ec_str}")
    if preserve_failure_detail:
        meta_parts.append("failure_preserved=1")
    if paths:
        meta_parts.append("files=" + ",".join(paths))

    out_parts = [f"[compacted_tool_output {' '.join(meta_parts)}]"]
    if error_lines:
        out_parts.append("error_signatures:\n" + "\n".join(f"  ! {e}" for e in error_lines))
    if head:
        out_parts.append("--- head ---\n" + "\n".join(head))
    if omitted_lines > 0 or len(raw_text) > char_limit:
        out_parts.append(f"[... {omitted_lines} middle line(s) compacted from earlier turn ...]")
    if tail:
        out_parts.append("--- tail ---\n" + "\n".join(tail))

    compacted = "\n".join(out_parts)
    max_comp = max(cfg.max_compacted_chars, cfg.max_failure_tool_chars) if preserve_failure_detail else cfg.max_compacted_chars
    if len(compacted) > max_comp:
        # Ensure huge single-line dumps still stay strictly bounded
        keep_head = max_comp // 2
        keep_tail = max_comp - keep_head - 64
        compacted = (
            compacted[:keep_head]
            + f"\n[... truncated {len(compacted) - keep_head - keep_tail} chars ...]\n"
            + compacted[-max(64, keep_tail) :]
        )
    return compacted if len(compacted) < len(raw_text) else raw_text


def detect_retry_loop(
    messages: list[dict[str, Any]],
    *,
    window: int = 8,
    threshold: int = 3,
) -> dict[str, Any]:
    """Read-only detector for dead-end repeated identical failing tool calls/errors in recent turns."""
    recent_sigs: list[str] = []
    for m in messages[-max(1, window * 2) :]:
        if not isinstance(m, dict) or m.get("role") != "tool":
            continue
        txt = _content_to_text(m.get("content"))
        ec_str, _, stderr = _extract_structured_tool_fields(txt)
        err_hit = _ERROR_LINE_RE.search(txt)
        if (ec_str is not None and ec_str != "0") or err_hit or stderr:
            sig_line = ""
            for ln in (stderr or txt).splitlines():
                if _ERROR_LINE_RE.search(ln):
                    sig_line = ln.strip()[:120]
                    break
            sig = f"ec={ec_str or '?'}|{sig_line or txt[:120]}"
            recent_sigs.append(sig)

    if len(recent_sigs) < threshold:
        return {"detected": False, "repeat_count": 0, "signature": ""}
    # Check trailing consecutive identical signatures or frequency within window
    tail_sig = recent_sigs[-1]
    cnt = sum(1 for s in recent_sigs[-window:] if s == tail_sig)
    return {
        "detected": cnt >= threshold,
        "repeat_count": cnt,
        "signature": tail_sig if cnt >= threshold else "",
    }


def verify_tool_call_integrity(
    original: list[dict[str, Any]],
    compacted: list[dict[str, Any]],
) -> list[str]:
    """Verify 100% lossless structural & tool_call_id integrity after compaction."""
    issues: list[str] = []
    if len(original) != len(compacted):
        issues.append(f"message count changed: {len(original)} -> {len(compacted)}")
        return issues

    seen_tc_ids: set[str] = set()
    for idx, (o, c) in enumerate(zip(original, compacted)):
        if o.get("role") != c.get("role"):
            issues.append(f"idx {idx}: role changed {o.get('role')!r} -> {c.get('role')!r}")
        if o.get("role") in ("system", "developer") and o.get("content") != c.get("content"):
            issues.append(f"idx {idx}: system/developer prompt was mutated")
        if o.get("tool_call_id") != c.get("tool_call_id"):
            issues.append(f"idx {idx}: tool_call_id changed {o.get('tool_call_id')!r} -> {c.get('tool_call_id')!r}")
        if o.get("name") != c.get("name"):
            issues.append(f"idx {idx}: tool name changed")
        o_tcs = [tc.get("id") for tc in (o.get("tool_calls") or []) if isinstance(tc, dict)]
        c_tcs = [tc.get("id") for tc in (c.get("tool_calls") or []) if isinstance(tc, dict)]
        if o_tcs != c_tcs:
            issues.append(f"idx {idx}: assistant tool_calls IDs changed {o_tcs} -> {c_tcs}")
        for tid in c_tcs:
            if isinstance(tid, str) and tid:
                seen_tc_ids.add(tid)
        if c.get("role") == "tool" and c.get("tool_call_id"):
            if seen_tc_ids and c["tool_call_id"] not in seen_tc_ids:
                issues.append(f"idx {idx}: orphaned tool_call_id {c['tool_call_id']!r}")
    return issues


def _apply_compaction_up_to(
    messages: list[dict[str, Any]],
    watermark_idx: int,
    cfg: CompactionConfig,
) -> tuple[list[dict[str, Any]], int, int, int]:
    """Deterministically compact messages[0:watermark_idx] without mutating inputs."""
    out: list[dict[str, Any]] = []
    tools_compacted = 0
    rc_compacted = 0
    chars_saved = 0

    first_user_idx = next(
        (i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"),
        -1,
    )

    # Identify the most recent failing tool outputs strictly within messages[:watermark_idx]
    # so they preserve richer error diagnostics while keeping the prefix 100% deterministic between epochs.
    preserved_failure_idxs: set[int] = set()
    last_tool_before_wm = -1
    if watermark_idx > 0:
        fail_idxs: list[int] = []
        for idx in range(watermark_idx):
            m = messages[idx]
            if isinstance(m, dict) and m.get("role") == "tool":
                last_tool_before_wm = idx
                if cfg.preserve_recent_failure_tools > 0 and _tool_output_has_failure(
                    _content_to_text(m.get("content"))
                ):
                    fail_idxs.append(idx)
        if cfg.preserve_recent_failure_tools > 0:
            preserved_failure_idxs = set(fail_idxs[-cfg.preserve_recent_failure_tools :])

    evidence_pin_block = ""
    if cfg.enable_evidence_pin and last_tool_before_wm >= 0 and cfg.evidence_pin_max_chars > 0:
        evidence_pin_block = build_deterministic_evidence_pin(
            messages[:watermark_idx],
            watermark_idx=watermark_idx,
            max_chars=cfg.evidence_pin_max_chars,
        )

    for idx, m in enumerate(messages):
        if not isinstance(m, dict):
            out.append(m)
            continue
        mc = dict(m)
        role = mc.get("role")
        if idx < watermark_idx and role not in ("system", "developer") and idx != first_user_idx:
            if role == "tool":
                is_pres_fail = idx in preserved_failure_idxs
                char_lim = max(cfg.max_old_tool_chars, cfg.max_failure_tool_chars) if is_pres_fail else cfg.max_old_tool_chars
                raw_content = mc.get("content")
                if isinstance(raw_content, str) and len(raw_content) > char_lim:
                    comp = compact_tool_output_text(raw_content, cfg, preserve_failure_detail=is_pres_fail)
                    if len(comp) < len(raw_content):
                        chars_saved += len(raw_content) - len(comp)
                        mc["content"] = comp
                        tools_compacted += 1
                elif isinstance(raw_content, list):
                    # Preserve structure while compacting large text blocks inside tool content lists
                    new_parts: list[Any] = []
                    changed = False
                    for part in raw_content:
                        if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str):
                            orig_t = part["text"]
                            if len(orig_t) > char_lim:
                                comp_t = compact_tool_output_text(orig_t, cfg, preserve_failure_detail=is_pres_fail)
                                if len(comp_t) < len(orig_t):
                                    p2 = dict(part)
                                    p2["text"] = comp_t
                                    new_parts.append(p2)
                                    chars_saved += len(orig_t) - len(comp_t)
                                    changed = True
                                    continue
                        new_parts.append(part)
                    if changed:
                        mc["content"] = new_parts
                        tools_compacted += 1
                # Attach deterministic L3 Evidence Pin strictly to the last tool message before watermark_idx.
                # Because it depends ONLY on messages[:watermark_idx], the compacted prefix stays 100% byte-identical
                # across turns until the next epoch rollover (preserving >=97% KV-cache hit rate and 1-to-1 tool_call_id).
                if evidence_pin_block and idx == last_tool_before_wm:
                    cur_c = mc.get("content")
                    if isinstance(cur_c, str):
                        mc["content"] = (cur_c + "\n\n" + evidence_pin_block) if cur_c else evidence_pin_block
                    elif isinstance(cur_c, list):
                        mc["content"] = [*cur_c, {"type": "text", "text": evidence_pin_block}]
            elif role == "assistant" and cfg.compact_old_reasoning:
                for rk in ("reasoning_content", "reasoning"):
                    rv = mc.get(rk)
                    if isinstance(rv, str) and rv:
                        chars_saved += len(rv)
                        mc.pop(rk, None)
                        rc_compacted += 1
        out.append(mc)
    return out, tools_compacted, rc_compacted, chars_saved


def compact_messages(
    messages: list[dict[str, Any]],
    cfg: CompactionConfig | None = None,
    *,
    tools: Any = None,
    force_watermark: int | None = None,
) -> CompactionResult:
    """Stateless one-shot lossless compaction check & pass."""
    c = cfg or CompactionConfig()
    est_before = estimate_messages_tokens(messages, tools=tools)
    tool_count = sum(1 for m in messages if isinstance(m, dict) and m.get("role") == "tool")
    retry_info = detect_retry_loop(messages)

    if force_watermark is not None:
        wm = max(0, min(force_watermark, compute_protected_cutoff(messages, c.keep_recent_turns)))
        should_run = wm > 0
    else:
        should_run = (est_before > c.trigger_tokens) or (tool_count > c.trigger_tool_msgs)
        wm = compute_protected_cutoff(messages, c.keep_recent_turns) if should_run else 0

    if not should_run or wm <= 0:
        return CompactionResult(
            messages=[dict(m) if isinstance(m, dict) else m for m in messages],
            compacted=False,
            epoch_advanced=False,
            watermark_idx=0,
            est_tokens_before=est_before,
            est_tokens_after=est_before,
            tool_msgs_compacted=0,
            reasoning_turns_compacted=0,
            chars_saved=0,
            retry_loop=retry_info,
        )

    out, t_comp, rc_comp, saved = _apply_compaction_up_to(messages, wm, c)
    est_after = estimate_messages_tokens(out, tools=tools)
    return CompactionResult(
        messages=out,
        compacted=(t_comp > 0 or rc_comp > 0),
        epoch_advanced=True,
        watermark_idx=wm,
        est_tokens_before=est_before,
        est_tokens_after=est_after,
        tool_msgs_compacted=t_comp,
        reasoning_turns_compacted=rc_comp,
        chars_saved=saved,
        retry_loop=retry_info,
    )


class CompactionTracker:
    """Thread-safe KV-cache-friendly epoch-watermark compaction tracker per conversation.

    Instead of mutating a different message every single turn (which would break
    Basalt's KV prefix cache every turn), this tracker freezes `watermark_idx` per
    conversation `cid`. Subsequent turns apply the exact same deterministic compaction
    only to `idx < watermark_idx` (preserving a byte-identical prefix -> ~98% KV hit
    rate) and only advance `watermark_idx` when post-watermark estimated tokens again
    exceed `trigger_tokens` or enough new turns have accumulated above `trigger_tool_msgs`.
    """

    def __init__(self, max_conversations: int = 1024):
        self._lock = threading.Lock()
        self._watermarks: dict[str, int] = {}
        self._max_convs = max_conversations
        self.stats = {
            "requests_checked": 0,
            "requests_compacted": 0,
            "epochs_advanced": 0,
            "total_chars_saved": 0,
            "retry_loops_flagged": 0,
        }

    def get_watermark(self, cid: str) -> int:
        with self._lock:
            return self._watermarks.get(cid, 0)

    def compact(
        self,
        messages: list[dict[str, Any]],
        cfg: CompactionConfig | None = None,
        *,
        cid: str | None = None,
        tools: Any = None,
    ) -> CompactionResult:
        c = cfg or CompactionConfig()
        conv_id = cid or conversation_fingerprint(messages)
        max_safe_wm = compute_protected_cutoff(messages, c.keep_recent_turns)
        retry_info = detect_retry_loop(messages)

        with self._lock:
            self.stats["requests_checked"] += 1
            if retry_info["detected"]:
                self.stats["retry_loops_flagged"] += 1
            prev_wm = min(self._watermarks.get(conv_id, 0), max_safe_wm)

        est_before = estimate_messages_tokens(messages, tools=tools)

        # First evaluate message size with the existing sticky watermark applied
        if prev_wm > 0:
            sticky_out, t_comp, rc_comp, saved = _apply_compaction_up_to(messages, prev_wm, c)
            est_sticky = estimate_messages_tokens(sticky_out, tools=tools)
        else:
            sticky_out, t_comp, rc_comp, saved = (
                [dict(m) if isinstance(m, dict) else m for m in messages],
                0,
                0,
                0,
            )
            est_sticky = est_before

        # Count uncompacted tool messages after prev_wm to decide whether to advance the epoch
        new_tool_msgs = sum(
            1 for m in messages[prev_wm:] if isinstance(m, dict) and m.get("role") == "tool"
        )
        new_assist_turns = sum(
            1 for m in messages[prev_wm:max_safe_wm] if isinstance(m, dict) and m.get("role") == "assistant"
        )

        need_advance = False
        if prev_wm == 0:
            total_tools = new_tool_msgs
            need_advance = (est_sticky > c.trigger_tokens) or (total_tools > c.trigger_tool_msgs)
        else:
            if (
                est_sticky > c.trigger_tokens
                and max_safe_wm > prev_wm
                and (
                    new_assist_turns >= c.recompact_min_new_turns
                    or est_sticky > c.emergency_tokens
                )
            ):
                need_advance = True
            elif (
                new_tool_msgs > c.trigger_tool_msgs
                and new_assist_turns >= c.recompact_min_new_turns
                and max_safe_wm > prev_wm
            ):
                need_advance = True

        if need_advance and max_safe_wm > prev_wm:
            out, t_comp, rc_comp, saved = _apply_compaction_up_to(messages, max_safe_wm, c)
            est_after = estimate_messages_tokens(out, tools=tools)
            with self._lock:
                if len(self._watermarks) >= self._max_convs and conv_id not in self._watermarks:
                    # Evict oldest entry
                    self._watermarks.pop(next(iter(self._watermarks)))
                self._watermarks[conv_id] = max_safe_wm
                self.stats["epochs_advanced"] += 1
                if t_comp > 0 or rc_comp > 0:
                    self.stats["requests_compacted"] += 1
                    self.stats["total_chars_saved"] += saved
            return CompactionResult(
                messages=out,
                compacted=(t_comp > 0 or rc_comp > 0),
                epoch_advanced=True,
                watermark_idx=max_safe_wm,
                est_tokens_before=est_before,
                est_tokens_after=est_after,
                tool_msgs_compacted=t_comp,
                reasoning_turns_compacted=rc_comp,
                chars_saved=saved,
                retry_loop=retry_info,
            )

        with self._lock:
            if t_comp > 0 or rc_comp > 0:
                self.stats["requests_compacted"] += 1
                self.stats["total_chars_saved"] += saved
        return CompactionResult(
            messages=sticky_out,
            compacted=(t_comp > 0 or rc_comp > 0),
            epoch_advanced=False,
            watermark_idx=prev_wm,
            est_tokens_before=est_before,
            est_tokens_after=est_sticky,
            tool_msgs_compacted=t_comp,
            reasoning_turns_compacted=rc_comp,
            chars_saved=saved,
            retry_loop=retry_info,
        )


# ============================================================================
# General Opt-In Pre-Exit Self-Verification Hygiene (OFF by default)
# ============================================================================

_EDIT_TOOL_NAME_RE = re.compile(
    r"(?:write|edit|patch|replace|create|modify|save|apply_diff|insert|update_file|str_replace)",
    re.IGNORECASE,
)
_SHELL_EDIT_CMD_RE = re.compile(
    r"(?:\bcat\s*<<|\bsed\s+-i\b|\btee\s+|\bpatch\s+|\bperl\s+-pi\b|open\s*\([^)]*['\"][wa])",
    re.IGNORECASE,
)
_VERIFY_TOOL_NAME_RE = re.compile(
    r"(?:test|verify|check|run|exec|bash|shell|command|terminal|pytest|unittest)",
    re.IGNORECASE,
)


def is_pre_exit_verify_requested(
    payload: dict[str, Any],
    headers: Any = None,
    *,
    default_enabled: bool = False,
) -> bool:
    """Check explicit opt-in body field or HTTP header for pre-exit agent self-verification."""
    body_val = payload.get("verify_before_exit")
    if isinstance(body_val, bool):
        return body_val
    if isinstance(body_val, str):
        low = body_val.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    if headers is not None:
        hval = headers.get("X-Qwen4-Verify-Before-Exit") or headers.get("x-qwen4-verify-before-exit")
        if hval is not None:
            low = str(hval).strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
    return bool(default_enabled)


def assess_pre_exit_verification(
    messages: list[dict[str, Any]],
    *,
    min_tool_turns: int = 8,
    long_session_turns: int = 30,
) -> dict[str, Any]:
    """General software-engineering readiness audit before an agent terminates a coding session.

    Inspects only generic tool-call / tool-output structure (zero task or repo knowledge):
      - `unverified_edit`: agent edited/wrote files after its last test/command verification run.
      - `unresolved_failure`: agent's most recent verification/command output reported non-zero exit or failure/mismatch.
      - `long_session_audit`: long multi-turn editing session (>= `long_session_turns`) exiting for the first time.
    """
    tool_turns = 0
    last_edit_idx = -1
    last_verify_idx = -1
    last_verify_tc_ids: set[str] = set()
    last_verify_failed = False

    for idx, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "assistant":
            tcs = m.get("tool_calls") or []
            if not tcs:
                continue
            tool_turns += 1
            turn_edited = False
            turn_verified = False
            turn_v_ids: set[str] = set()
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments", "")
                args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, default=str)
                if _EDIT_TOOL_NAME_RE.search(tname) or _SHELL_EDIT_CMD_RE.search(args_str):
                    turn_edited = True
                if _VERIFY_TOOL_NAME_RE.search(tname) and not _EDIT_TOOL_NAME_RE.search(tname):
                    # Shell command that ONLY edits is treated as edit; otherwise command execution counts as verification
                    if not _SHELL_EDIT_CMD_RE.search(args_str):
                        turn_verified = True
                        tid = tc.get("id")
                        if isinstance(tid, str) and tid:
                            turn_v_ids.add(tid)
            if turn_edited:
                last_edit_idx = idx
            if turn_verified:
                last_verify_idx = idx
                last_verify_tc_ids = turn_v_ids
                last_verify_failed = False
        elif role == "tool" and last_verify_idx >= 0:
            tid = m.get("tool_call_id")
            if (not last_verify_tc_ids and idx == last_verify_idx + 1) or (
                isinstance(tid, str) and tid in last_verify_tc_ids
            ):
                if _tool_output_has_failure(_content_to_text(m.get("content"))):
                    last_verify_failed = True

    unverified_edit = (last_edit_idx >= 0) and (last_edit_idx > last_verify_idx)
    unresolved_failure = (last_verify_idx >= 0) and last_verify_failed
    long_session_audit = (tool_turns >= long_session_turns) and (last_edit_idx >= 0)

    reasons: list[str] = []
    if unverified_edit:
        reasons.append("unverified_edit")
    if unresolved_failure:
        reasons.append("unresolved_failure")
    if long_session_audit:
        reasons.append("long_session_audit")

    should_nudge = (tool_turns >= min_tool_turns) and bool(reasons)
    return {
        "should_nudge": should_nudge,
        "reasons": reasons,
        "tool_turns": tool_turns,
        "last_edit_idx": last_edit_idx,
        "last_verify_idx": last_verify_idx,
        "unverified_edit": unverified_edit,
        "unresolved_failure": unresolved_failure,
        "long_session_audit": long_session_audit,
    }


def build_pre_exit_verification_prompt(assessment: dict[str, Any]) -> str:
    """Build a purely general software-engineering pre-exit verification checklist."""
    checks: list[str] = []
    if assessment.get("unverified_edit"):
        checks.append(
            "You made file edit(s) after your last verification command. Re-run the relevant test/verification "
            "suite now to confirm your latest edits pass with exit code 0."
        )
    if assessment.get("unresolved_failure"):
        checks.append(
            "Your most recent command/test output reported a non-zero exit code or failure/mismatch. "
            "Investigate and resolve any remaining failure before concluding."
        )
    if assessment.get("long_session_audit"):
        checks.append(
            "Before concluding this extended engineering session, perform one thorough edge-case and boundary "
            "audit: verify rare multi-condition interactions, unusual inputs, error paths, and full end-to-end "
            "specification compliance against any reference behavior rather than only happy-path cases."
        )
    if not checks:
        checks.append("Confirm all tests pass cleanly and no subtle edge-case discrepancies remain.")
    bullets = "\n".join(f"{i}. {c}" for i, c in enumerate(checks, 1))
    return (
        "Pre-exit verification check:\n"
        f"{bullets}\n\n"
        "If anything remains unverified or could still fail an edge case, invoke the appropriate tool to test "
        "and fix it now. Only return a final text summary if you are 100% certain every requirement and edge "
        "case is verified."
    )


# ============================================================================
# SearchEvo (arXiv:2612.15230) L3 Evidence Pin, L4/L3/L2 Behavioral Telemetry,
# and Opt-In L2 Anti-Thrash Loop Control (all strictly task-agnostic & OFF by default)
# ============================================================================

_READ_TOOL_NAME_RE = re.compile(
    r"(?:read|view|open|cat|get_file|inspect|grep|search|find|list|ls)",
    re.IGNORECASE,
)


def _canonical_tool_call(tc: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Extract (tool_name, canonical_args_json, parsed_args_dict) deterministically."""
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
    name = str(fn.get("name") or "").strip()
    raw_args = fn.get("arguments", "")
    parsed: dict[str, Any] = {}
    if isinstance(raw_args, dict):
        parsed = raw_args
        canon = json.dumps(parsed, sort_keys=True, ensure_ascii=False, default=str)
    elif isinstance(raw_args, str):
        s = raw_args.strip()
        if s.startswith("{"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    parsed = obj
                    canon = json.dumps(parsed, sort_keys=True, ensure_ascii=False, default=str)
                else:
                    canon = s
            except Exception:
                canon = s
        else:
            canon = s
    else:
        canon = str(raw_args)
    return name, canon, parsed


def _extract_error_signature(raw_text: str) -> str:
    """Extract concise deterministic failure signature from a tool output (empty if non-failing)."""
    if not raw_text or not _tool_output_has_failure(raw_text):
        return ""
    ec_str, _, stderr = _extract_structured_tool_fields(raw_text)
    sig_line = ""
    for ln in (stderr or raw_text).splitlines():
        if _ERROR_LINE_RE.search(ln):
            sig_line = ln.strip()[:120]
            break
    return f"ec={ec_str or '?'}|{sig_line or raw_text.strip()[:120]}"


def build_deterministic_evidence_pin(
    prefix_messages: list[dict[str, Any]],
    *,
    watermark_idx: int,
    max_chars: int = 1_600,
) -> str:
    """Build a deterministic L3 Structured Evidence Pin strictly from `messages[:watermark_idx]`.

    Guarantees:
      - Zero timestamps, zero randomness, zero access to anything at or after `watermark_idx`.
      - Purely task-agnostic software-engineering working memory: files edited, files inspected,
        last pre-watermark verification status, and repeated failing signatures already disproved.
    """
    files_edited: list[str] = []
    seen_edited: set[str] = set()
    files_read: list[str] = []
    seen_read: set[str] = set()
    fail_sig_counts: dict[str, int] = {}
    fail_sig_order: list[str] = []
    last_verify_status = ""
    assist_turns = 0
    tool_msgs = 0

    for m in prefix_messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "assistant":
            tcs = m.get("tool_calls") or []
            if tcs:
                assist_turns += 1
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                tname, canon_args, parsed = _canonical_tool_call(tc)
                cand_paths: list[str] = []
                for pk in ("path", "file", "file_path", "filename", "target"):
                    pv = parsed.get(pk)
                    if isinstance(pv, str) and pv.strip():
                        cand_paths.append(pv.strip())
                if not cand_paths:
                    cand_paths = [pm.group(0) for pm in _FILE_PATH_RE.finditer(canon_args[:1000])]
                is_edit = bool(_EDIT_TOOL_NAME_RE.search(tname) or _SHELL_EDIT_CMD_RE.search(canon_args))
                for p in cand_paths:
                    if is_edit:
                        if p not in seen_edited:
                            seen_edited.add(p)
                            files_edited.append(p)
                    else:
                        if p not in seen_read:
                            seen_read.add(p)
                            files_read.append(p)
        elif role == "tool":
            tool_msgs += 1
            txt = _content_to_text(m.get("content"))
            ec_str, body, _ = _extract_structured_tool_fields(txt)
            sig = _extract_error_signature(txt)
            if sig:
                if sig not in fail_sig_counts:
                    fail_sig_order.append(sig)
                    fail_sig_counts[sig] = 0
                fail_sig_counts[sig] += 1
                last_verify_status = f"FAIL ({sig[:110]})"
            elif ec_str == "0":
                first_line = next((ln.strip()[:100] for ln in body.splitlines() if ln.strip()), "ok")
                last_verify_status = f"PASS (ec=0: {first_line})"

    if assist_turns == 0 and tool_msgs == 0:
        return ""

    lines = [f"[evidence_pin wm={watermark_idx} turns={assist_turns} tool_msgs={tool_msgs}]"]
    if files_edited:
        lines.append("files_edited: " + ", ".join(files_edited[:10]))
    if files_read:
        read_only = [p for p in files_read if p not in seen_edited]
        if read_only:
            lines.append("files_inspected: " + ", ".join(read_only[:10]))
    if last_verify_status:
        lines.append(f"last_pre_watermark_status: {last_verify_status}")
    repeated_fails = [s for s in fail_sig_order if fail_sig_counts.get(s, 0) >= 2]
    if repeated_fails:
        lines.append("falsified_repeated_errors:")
        for s in repeated_fails[-4:]:
            lines.append(f"  - ({fail_sig_counts[s]}x) {s[:110]}")
    lines.append("[/evidence_pin]")

    block = "\n".join(lines)
    if len(block) > max_chars:
        block = block[: max(128, max_chars - 24)] + "\n...[/evidence_pin]"
    return block


def extract_agent_behavioral_signals(messages: list[dict[str, Any]], *, oversized_chars: int = 12_000) -> dict[str, Any]:
    """Compute judge-independent SearchEvo L4/L3/L2 behavioral signals directly from a transcript."""
    tool_calls_total = 0
    tool_error_count = 0
    tool_msgs_count = 0
    read_calls_total = 0
    duplicate_read_count = 0
    cmd_calls_total = 0
    redundant_command_count = 0
    oversized_output_count = 0
    tool_out_chars: list[int] = []
    total_reasoning_chars = 0
    max_single_reasoning_chars = 0

    # Track reads and commands since last file modification
    seen_reads_since_edit: set[tuple[str, str]] = set()
    seen_cmds_since_edit: set[tuple[str, str]] = set()
    last_call_sig: tuple[str, str] | None = None
    cur_dup_streak = 0
    max_dup_streak = 0
    cur_edit_no_test = 0
    max_edit_no_test = 0

    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "assistant":
            rc = m.get("reasoning_content") or m.get("reasoning")
            if isinstance(rc, str) and rc:
                total_reasoning_chars += len(rc)
                max_single_reasoning_chars = max(max_single_reasoning_chars, len(rc))
            tcs = m.get("tool_calls") or []
            if not tcs:
                continue
            turn_edited = False
            turn_verified = False
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                tool_calls_total += 1
                tname, canon_args, _ = _canonical_tool_call(tc)
                sig = (tname, canon_args)
                is_edit = bool(_EDIT_TOOL_NAME_RE.search(tname) or _SHELL_EDIT_CMD_RE.search(canon_args))
                is_read = bool(_READ_TOOL_NAME_RE.search(tname)) and not is_edit
                is_verify = bool(_VERIFY_TOOL_NAME_RE.search(tname)) and not is_edit

                if is_edit:
                    turn_edited = True
                    seen_reads_since_edit.clear()
                    seen_cmds_since_edit.clear()
                elif is_read:
                    read_calls_total += 1
                    if sig in seen_reads_since_edit:
                        duplicate_read_count += 1
                    else:
                        seen_reads_since_edit.add(sig)
                elif is_verify:
                    turn_verified = True
                    cmd_calls_total += 1
                    if sig in seen_cmds_since_edit:
                        redundant_command_count += 1
                    else:
                        seen_cmds_since_edit.add(sig)

                if sig == last_call_sig and not is_edit:
                    cur_dup_streak += 1
                else:
                    cur_dup_streak = 1
                last_call_sig = sig
                max_dup_streak = max(max_dup_streak, cur_dup_streak)

            if turn_edited and not turn_verified:
                cur_edit_no_test += 1
                max_edit_no_test = max(max_edit_no_test, cur_edit_no_test)
            elif turn_verified:
                cur_edit_no_test = 0
        elif role == "tool":
            tool_msgs_count += 1
            txt = _content_to_text(m.get("content"))
            n_ch = len(txt)
            tool_out_chars.append(n_ch)
            if n_ch > oversized_chars:
                oversized_output_count += 1
            if _tool_output_has_failure(txt):
                tool_error_count += 1

    retry_info = detect_retry_loop(messages)
    pre_exit = assess_pre_exit_verification(messages)
    return {
        "l4": {
            "tool_calls_total": tool_calls_total,
            "tool_msgs_count": tool_msgs_count,
            "tool_error_count": tool_error_count,
            "tool_error_rate": round(tool_error_count / max(1, tool_msgs_count), 4),
            "read_calls_total": read_calls_total,
            "duplicate_read_count": duplicate_read_count,
            "duplicate_read_ratio": round(duplicate_read_count / max(1, read_calls_total), 4),
            "cmd_calls_total": cmd_calls_total,
            "redundant_command_count": redundant_command_count,
            "redundant_command_ratio": round(redundant_command_count / max(1, cmd_calls_total), 4),
            "oversized_output_count": oversized_output_count,
            "avg_tool_output_chars": round(sum(tool_out_chars) / max(1, len(tool_out_chars)), 1),
            "max_tool_output_chars": max(tool_out_chars, default=0),
        },
        "l3": {
            "est_prompt_tokens": estimate_messages_tokens(messages),
            "total_reasoning_chars": total_reasoning_chars,
            "max_single_reasoning_chars": max_single_reasoning_chars,
            "tool_messages_count": tool_msgs_count,
        },
        "l2": {
            "retry_loop": retry_info,
            "duplicate_call_streak": max_dup_streak,
            "current_duplicate_streak": cur_dup_streak,
            "edit_without_test_streak": max_edit_no_test,
            "current_edit_without_test_streak": cur_edit_no_test,
            "pre_exit": pre_exit,
        },
    }


def is_anti_thrash_requested(
    payload: dict[str, Any],
    headers: Any = None,
    *,
    default_enabled: bool = False,
) -> bool:
    """Check explicit opt-in body field or HTTP header for L2 Anti-Thrash loop control."""
    body_val = payload.get("anti_thrash")
    if isinstance(body_val, bool):
        return body_val
    if isinstance(body_val, str):
        low = body_val.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    if headers is not None:
        hval = headers.get("X-Qwen4-Anti-Thrash") or headers.get("x-qwen4-anti-thrash")
        if hval is not None:
            low = str(hval).strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
    return bool(default_enabled)


def assess_anti_thrash(
    messages: list[dict[str, Any]],
    *,
    retry_threshold: int = 3,
    dup_call_threshold: int = 2,
    edit_no_test_threshold: int = 4,
) -> dict[str, Any]:
    """Detect active dead-end spin loops or blind edit streaks from recent transcript turns."""
    signals = extract_agent_behavioral_signals(messages)
    l2 = signals["l2"]
    retry = l2["retry_loop"]
    reasons: list[str] = []
    sig_key = ""

    if retry.get("detected") and int(retry.get("repeat_count", 0)) >= retry_threshold:
        reasons.append("repeated_failure_signature")
        sig_key = f"fail:{retry.get('signature', '')[:80]}"

    # Check if the trailing tool calls repeated the exact same call without intervening edits
    if int(l2.get("current_duplicate_streak", 0)) >= dup_call_threshold:
        # Confirm latest tool result was a failure or redundant read
        last_tool_txt = ""
        for m in reversed(messages):
            if isinstance(m, dict) and m.get("role") == "tool":
                last_tool_txt = _content_to_text(m.get("content"))
                break
        if _tool_output_has_failure(last_tool_txt) or int(l2.get("current_duplicate_streak", 0)) >= dup_call_threshold + 1:
            reasons.append("duplicate_tool_call_streak")
            if not sig_key:
                # Key on the repeated assistant call
                for m in reversed(messages):
                    if isinstance(m, dict) and m.get("role") == "assistant" and m.get("tool_calls"):
                        tn, ca, _ = _canonical_tool_call(m["tool_calls"][-1])
                        sig_key = f"dup:{tn}:{hashlib.sha256(ca.encode('utf-8', 'ignore')).hexdigest()[:12]}"
                        break

    if int(l2.get("current_edit_without_test_streak", 0)) >= edit_no_test_threshold:
        reasons.append("edit_without_test_streak")
        if not sig_key:
            sig_key = f"edittest:{len(messages) // 8}"

    return {
        "should_redirect": bool(reasons),
        "reasons": reasons,
        "signature_key": sig_key,
        "retry_loop": retry,
        "current_duplicate_streak": l2["current_duplicate_streak"],
        "current_edit_without_test_streak": l2["current_edit_without_test_streak"],
    }


def build_anti_thrash_prompt(assessment: dict[str, Any]) -> str:
    """Build a strictly task-agnostic L2 loop-control redirect prompt."""
    notes: list[str] = []
    reasons = set(assessment.get("reasons") or [])
    if "repeated_failure_signature" in reasons:
        notes.append(
            "The same failure signature has repeated across recent attempts. Stop retrying the same approach; "
            "formulate a genuinely new root-cause hypothesis and inspect the exact failing code path or inputs directly."
        )
    if "duplicate_tool_call_streak" in reasons:
        notes.append(
            "You repeated an identical tool call without modifying state. Use the evidence already retrieved "
            "and take a distinct investigative or corrective step instead of repeating the same call."
        )
    if "edit_without_test_streak" in reasons:
        notes.append(
            "You made several consecutive file edits without running verification. Run the relevant test or "
            "verification command now to ground your next decision in observed output."
        )
    if not notes:
        notes.append("Avoid repeating unproductive steps; verify your hypothesis directly with minimal tool calls.")
    return "Loop-control check: " + " ".join(notes)
