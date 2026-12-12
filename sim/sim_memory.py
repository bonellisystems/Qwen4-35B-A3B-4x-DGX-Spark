#!/usr/bin/env python3
"""Self-Improvement Memory (SIM, arXiv:2611.18856).

Implements a structured, append-only Self-Improvement Memory following
"Self-Improvement Memory Enables Continual Recursive Self-Improvement"
(arXiv:2611.18856): instead of retaining only winning artifacts/patches, every
recursive self-improvement (RSI) iteration persists its problem cluster,
context, hypothesis, patch summary, predicted vs. observed outcome, verdict
(`retained` | `revised` | `discarded`), and explicit `regression_guard`.

Zero external dependencies beyond Python 3.10+ stdlib.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_VERDICTS: frozenset[str] = frozenset({"retained", "revised", "discarded"})
REQUIRED_CONTEXT_KEYS: tuple[str, ...] = ("model", "quant", "engine_sha", "benchmark")
DEFAULT_MEMORY_PATH: Path = Path(__file__).resolve().parent / "memory.jsonl"

# Conservative OpSec patterns to ensure SIM records never leak private infra details.
_OPSEC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private_ipv4_10", re.compile(r"\b10\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")),
    ("private_ipv4_192_168", re.compile(r"\b192\.168\.\d{1,3}\.\d{1,3}\b")),
    ("private_ipv4_172", re.compile(r"\b172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b")),
    ("unix_home_user", re.compile(r"/home/[A-Za-z0-9._-]+/")),
    ("windows_user_path", re.compile(r"[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\")),
    ("secret_token", re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,})\b")),
)


def audit_opsec(text: str) -> list[str]:
    """Return list of OpSec rule names triggered in `text` (empty if clean)."""
    hits: list[str] = []
    for name, pat in _OPSEC_PATTERNS:
        if pat.search(text):
            hits.append(name)
    return hits


@dataclass
class SIMRecord:
    """One structured Self-Improvement Memory record (arXiv:2611.18856)."""

    id: str
    problem_cluster: str
    context: dict[str, Any]
    hypothesis: str
    patch_summary: str
    predicted_outcome: str
    observed_outcome: str
    verdict: str
    regression_guard: str
    timestamp: str = field(default_factory=lambda: dt.datetime.now(dt.timezone.utc).isoformat())

    def validate(self, check_opsec: bool = True) -> list[str]:
        """Validate required schema fields, verdict enum, context keys, and OpSec hygiene."""
        errors: list[str] = []
        for field_name in (
            "id",
            "problem_cluster",
            "hypothesis",
            "patch_summary",
            "predicted_outcome",
            "observed_outcome",
            "regression_guard",
            "timestamp",
        ):
            val = getattr(self, field_name)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"missing or empty required string field: {field_name}")

        if self.verdict not in VALID_VERDICTS:
            errors.append(f"invalid verdict {self.verdict!r}; must be one of {sorted(VALID_VERDICTS)}")

        if not isinstance(self.context, dict):
            errors.append("context must be a dict")
        else:
            for k in ("model", "quant", "engine_sha"):
                if not isinstance(self.context.get(k), str) or not str(self.context.get(k)).strip():
                    errors.append(f"context missing required non-empty key: {k}")
            if not (
                (isinstance(self.context.get("benchmark"), str) and self.context["benchmark"].strip())
                or (isinstance(self.context.get("workload"), str) and self.context["workload"].strip())
            ):
                errors.append("context must include non-empty 'benchmark' or 'workload'")

        if check_opsec:
            serialized = json.dumps(self.to_dict(), ensure_ascii=False)
            opsec_hits = audit_opsec(serialized)
            if opsec_hits:
                errors.append(f"opsec violation(s): {', '.join(opsec_hits)}")
        return errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "problem_cluster": self.problem_cluster,
            "context": dict(self.context),
            "hypothesis": self.hypothesis,
            "patch_summary": self.patch_summary,
            "predicted_outcome": self.predicted_outcome,
            "observed_outcome": self.observed_outcome,
            "verdict": self.verdict,
            "regression_guard": self.regression_guard,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SIMRecord":
        return cls(
            id=str(data.get("id", "")),
            problem_cluster=str(data.get("problem_cluster", "")),
            context=dict(data.get("context") or {}) if isinstance(data.get("context"), dict) else {},
            hypothesis=str(data.get("hypothesis", "")),
            patch_summary=str(data.get("patch_summary", "")),
            predicted_outcome=str(data.get("predicted_outcome", "")),
            observed_outcome=str(data.get("observed_outcome", "")),
            verdict=str(data.get("verdict", "")),
            regression_guard=str(data.get("regression_guard", "")),
            timestamp=str(data.get("timestamp", "")),
        )


class SIMMemory:
    """Append-only JSONL Self-Improvement Memory store with rationale query & reporting."""

    def __init__(self, path: Path | str = DEFAULT_MEMORY_PATH):
        self.path = Path(path)

    def load_all(self) -> list[SIMRecord]:
        if not self.path.is_file():
            return []
        records: list[SIMRecord] = []
        for lineno, raw in enumerate(self.path.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {lineno} of {self.path}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object on line {lineno} of {self.path}")
            records.append(SIMRecord.from_dict(obj))
        return records

    def append(self, record: SIMRecord, *, check_opsec: bool = True, allow_duplicate_id: bool = False) -> SIMRecord:
        errs = record.validate(check_opsec=check_opsec)
        if errs:
            raise ValueError(f"SIMRecord validation failed ({record.id!r}): {'; '.join(errs)}")
        if not allow_duplicate_id and self.path.is_file():
            existing_ids = {r.id for r in self.load_all()}
            if record.id in existing_ids:
                raise ValueError(f"Duplicate SIMRecord id: {record.id!r}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        return record

    def query(
        self,
        *,
        problem_cluster: str | None = None,
        verdict: str | None = None,
        model: str | None = None,
        quant: str | None = None,
        benchmark: str | None = None,
        text: str | None = None,
        limit: int | None = None,
    ) -> list[SIMRecord]:
        """Filter SIM records by cluster, verdict, context facets, or keyword substring."""
        if verdict is not None and verdict not in VALID_VERDICTS:
            raise ValueError(f"Invalid verdict filter {verdict!r}")
        out: list[SIMRecord] = []
        q_cluster = problem_cluster.lower() if problem_cluster else None
        q_model = model.lower() if model else None
        q_quant = quant.lower() if quant else None
        q_bench = benchmark.lower() if benchmark else None
        q_text = text.lower() if text else None

        for rec in self.load_all():
            if q_cluster and q_cluster not in rec.problem_cluster.lower():
                continue
            if verdict and rec.verdict != verdict:
                continue
            ctx = rec.context
            if q_model and q_model not in str(ctx.get("model", "")).lower():
                continue
            if q_quant and q_quant not in str(ctx.get("quant", "")).lower():
                continue
            if q_bench:
                bval = f"{ctx.get('benchmark', '')} {ctx.get('workload', '')}".lower()
                if q_bench not in bval:
                    continue
            if q_text:
                blob = " ".join([
                    rec.id,
                    rec.problem_cluster,
                    rec.hypothesis,
                    rec.patch_summary,
                    rec.predicted_outcome,
                    rec.observed_outcome,
                    rec.regression_guard,
                    json.dumps(rec.context, ensure_ascii=False),
                ]).lower()
                if q_text not in blob:
                    continue
            out.append(rec)
        if limit is not None and limit >= 0:
            return out[-limit:] if limit > 0 else []
        return out

    def get_dead_ends(self, problem_cluster: str | None = None) -> list[SIMRecord]:
        """Return discarded hypotheses (confirmed dead ends) to prevent re-exploration."""
        return self.query(problem_cluster=problem_cluster, verdict="discarded")

    def get_regression_guards(self, problem_cluster: str | None = None) -> list[tuple[str, str, str]]:
        """Return (id, problem_cluster, regression_guard) triples for active safety rails."""
        return [(r.id, r.problem_cluster, r.regression_guard) for r in self.query(problem_cluster=problem_cluster)]

    def retrieve_relevant(self, query_text: str, *, top_k: int = 5) -> list[SIMRecord]:
        """Lightweight lexical TF-overlap retrieval of prior RSI lessons for a new hypothesis."""
        tokens = {t for t in re.findall(r"[a-z0-9_]+", query_text.lower()) if len(t) >= 3}
        if not tokens:
            return self.load_all()[-top_k:]
        scored: list[tuple[int, int, SIMRecord]] = []
        for idx, rec in enumerate(self.load_all()):
            blob = " ".join([
                rec.problem_cluster,
                rec.hypothesis,
                rec.patch_summary,
                rec.observed_outcome,
                rec.regression_guard,
                json.dumps(rec.context, ensure_ascii=False),
            ]).lower()
            rec_tokens = set(re.findall(r"[a-z0-9_]+", blob))
            overlap = len(tokens & rec_tokens)
            # Boost discarded & revised lessons slightly so RSI avoids known traps
            bonus = 1 if (overlap > 0 and rec.verdict in ("discarded", "revised")) else 0
            if overlap > 0:
                scored.append((overlap + bonus, idx, rec))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [r for _, _, r in scored[:top_k]]

    def verify_invariants(self, *, check_opsec: bool = True) -> dict[str, Any]:
        """Audit entire memory store for schema validity, unique IDs, and OpSec hygiene."""
        records = self.load_all()
        seen_ids: set[str] = set()
        issues: list[str] = []
        for rec in records:
            if rec.id in seen_ids:
                issues.append(f"{rec.id}: duplicate id")
            seen_ids.add(rec.id)
            for err in rec.validate(check_opsec=check_opsec):
                issues.append(f"{rec.id}: {err}")
        return {
            "ok": len(issues) == 0,
            "path": str(self.path),
            "total_records": len(records),
            "issues": issues,
        }

    def summarize(self) -> dict[str, Any]:
        records = self.load_all()
        by_verdict = Counter(r.verdict for r in records)
        by_cluster = Counter(r.problem_cluster for r in records)
        return {
            "path": str(self.path),
            "total_records": len(records),
            "verdicts": {
                "retained": by_verdict.get("retained", 0),
                "revised": by_verdict.get("revised", 0),
                "discarded": by_verdict.get("discarded", 0),
            },
            "problem_clusters": dict(sorted(by_cluster.items())),
            "dead_end_ids": [r.id for r in records if r.verdict == "discarded"],
            "revised_ids": [r.id for r in records if r.verdict == "revised"],
            "latest_timestamp": records[-1].timestamp if records else None,
        }

    def render_markdown_report(self, *, problem_cluster: str | None = None, limit: int | None = None) -> str:
        """Render a concise Markdown SIM report for CLI inspection and Nighttime Dreaming."""
        all_records = self.query(problem_cluster=problem_cluster, limit=limit)
        summary = self.summarize()
        lines = [
            "# Self-Improvement Memory (SIM — arXiv:2611.18856) Report",
            f"- **Store:** `{self.path}`",
            f"- **Total Records:** `{summary['total_records']}` "
            f"(retained=`{summary['verdicts']['retained']}`, "
            f"revised=`{summary['verdicts']['revised']}`, "
            f"discarded=`{summary['verdicts']['discarded']}`)",
            f"- **Problem Clusters:** `{len(summary['problem_clusters'])}` "
            f"({', '.join(f'{k}:{v}' for k, v in summary['problem_clusters'].items())})",
            "",
            "| ID | Cluster | Verdict | Patch Summary | Observed Outcome | Regression Guard |",
            "|---|---|---|---|---|---|",
        ]
        for r in all_records:
            ps = r.patch_summary.replace("|", "\\|")
            ob = r.observed_outcome.replace("|", "\\|")
            rg = r.regression_guard.replace("|", "\\|")
            lines.append(f"| `{r.id}` | `{r.problem_cluster}` | `{r.verdict}` | {ps} | {ob} | {rg} |")
        return "\n".join(lines) + "\n"


def load_default_memory(path: Path | str | None = None) -> SIMMemory:
    return SIMMemory(Path(path) if path else DEFAULT_MEMORY_PATH)


def main() -> int:
    ap = argparse.ArgumentParser(description="SIM (arXiv:2611.18856) Self-Improvement Memory CLI")
    ap.add_argument("--memory", default=str(DEFAULT_MEMORY_PATH), help="Path to SIM memory.jsonl")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rep = sub.add_parser("report", help="Print Markdown or JSON SIM report")
    p_rep.add_argument("--cluster", default=None)
    p_rep.add_argument("--json", action="store_true")

    p_q = sub.add_parser("query", help="Query SIM records")
    p_q.add_argument("--cluster", default=None)
    p_q.add_argument("--verdict", default=None, choices=sorted(VALID_VERDICTS))
    p_q.add_argument("--model", default=None)
    p_q.add_argument("--benchmark", default=None)
    p_q.add_argument("--text", default=None)

    sub.add_parser("verify", help="Verify schema, unique IDs, and OpSec invariants")

    args = ap.parse_args()
    mem = SIMMemory(args.memory)
    if args.cmd == "report":
        if args.json:
            print(json.dumps(mem.summarize(), indent=2))
        else:
            print(mem.render_markdown_report(problem_cluster=args.cluster))
        return 0
    if args.cmd == "query":
        recs = mem.query(
            problem_cluster=args.cluster,
            verdict=args.verdict,
            model=args.model,
            benchmark=args.benchmark,
            text=args.text,
        )
        print(json.dumps([r.to_dict() for r in recs], indent=2))
        return 0
    if args.cmd == "verify":
        res = mem.verify_invariants(check_opsec=True)
        print(json.dumps(res, indent=2))
        return 0 if res["ok"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
