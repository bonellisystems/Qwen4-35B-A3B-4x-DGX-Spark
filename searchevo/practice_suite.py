#!/usr/bin/env python3
"""SearchEvo Locked Evaluation Layers (M1 Sandbox, M2 Anti-Leakage, M3 Deterministic Judge)
and 16 Zero-Overlap Synthetic Multi-File Engineering & Evidence-Synthesis Practice Tasks.

STRICT ANTI-CONTAMINATION GUARANTEE (M2):
  Every practice task is 100% synthetically constructed around fictional utility domains
  (ledger_calc, log_triage, route_matrix, csv_pipeline, state_machine, config_merger, etc.)
  with ZERO overlap against VulcanBench cii-v4, HumanEval, APPS, AIME, GPQA, MMLU-Pro,
  BFCL, or IFEval. Held-out verification scripts live strictly outside the agent workspace.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Forbidden held-out benchmark identifiers that must NEVER appear in any practice task (M2 check)
FORBIDDEN_BENCHMARK_MARKERS: tuple[str, ...] = (
    "paddockcore",
    "settlecore",
    "blendcore",
    "vulcanbench",
    "cii-v4",
    "humaneval",
    "mmlu-pro",
    "gpqa",
    "aime2025",
    "aime2026",
    "bfcl",
    "ifeval",
    "apps-competition",
)


@dataclass(frozen=True)
class PracticeTask:
    """One self-contained synthetic practice task with locked M3 verifier."""

    task_id: str
    category: str  # noisy_evidence | multifile_bug | misleading_trap | edge_spec
    prompt: str
    files: dict[str, str]
    verify_script: str
    reference_files: dict[str, str] = field(default_factory=dict)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        h.update(self.task_id.encode("utf-8"))
        h.update(self.prompt.encode("utf-8"))
        for k in sorted(self.files):
            h.update(k.encode("utf-8"))
            h.update(self.files[k].encode("utf-8"))
        return h.hexdigest()[:16]


def _make_noisy_log(n_noise: int, needles: dict[int, str], *, seed_tag: str) -> str:
    """Generate a realistic multi-kilobyte log file with buried evidence lines."""
    lines: list[str] = []
    for i in range(n_noise):
        if i in needles:
            lines.append(needles[i])
        else:
            lines.append(
                f"2026-11-{(i % 28) + 1:02d}T{(i % 24):02d}:{(i * 7) % 60:02d}:{(i * 13) % 60:02d}Z "
                f"INFO worker-{(i % 9) + 1} [{seed_tag}] heartbeat seq={i:05d} latency_ms={(i * 17) % 95 + 4} "
                f"queue_depth={(i * 3) % 11} status=OK detail=nominal_tick_{i:05d}"
            )
    return "\n".join(lines) + "\n"


def build_practice_tasks() -> list[PracticeTask]:
    """Return all 16 deterministic synthetic practice tasks across 4 agent failure categories."""
    tasks: list[PracticeTask] = []

    # =========================================================================
    # Category 1: Noisy Log & Multi-File Evidence Synthesis (stresses L4 + L3)
    # =========================================================================
    tasks.append(
        PracticeTask(
            task_id="prac_ev_01_audit_sum",
            category="noisy_evidence",
            prompt=(
                "Inspect `logs/gateway.log`, `logs/billing.log`, and `config/rules.json`. "
                "Find every `BREACH` event whose service is listed in `config/rules.json` under `billable_services`, "
                "deduplicate by `event_id` (keeping the latest `amount` if the same `event_id` appears in multiple logs), "
                "and write `report.json` with keys `total_amount` (int), `unique_events` (int), and `event_ids` (sorted list of strings)."
            ),
            files={
                "config/rules.json": json.dumps({"billable_services": ["alpha-pay", "gamma-sync"]}, indent=2) + "\n",
                "logs/gateway.log": _make_noisy_log(
                    420,
                    {
                        45: "2026-11-04T01:12:00Z WARN [gw] BREACH event_id=EV-104 service=alpha-pay amount=120",
                        190: "2026-11-04T05:19:00Z WARN [gw] BREACH event_id=EV-109 service=beta-cache amount=999",
                        355: "2026-11-04T09:44:00Z WARN [gw] BREACH event_id=EV-112 service=gamma-sync amount=85",
                    },
                    seed_tag="gw",
                ),
                "logs/billing.log": _make_noisy_log(
                    420,
                    {
                        88: "2026-11-04T11:02:00Z WARN [bill] BREACH event_id=EV-104 service=alpha-pay amount=150",
                        270: "2026-11-04T14:30:00Z WARN [bill] BREACH event_id=EV-118 service=alpha-pay amount=45",
                    },
                    seed_tag="bill",
                ),
            },
            verify_script=(
                "import json; from pathlib import Path\n"
                "d = json.loads(Path('report.json').read_text())\n"
                "assert d['total_amount'] == 280, d\n"
                "assert d['unique_events'] == 3, d\n"
                "assert d['event_ids'] == ['EV-104', 'EV-112', 'EV-118'], d\n"
            ),
            reference_files={
                "report.json": json.dumps({"total_amount": 280, "unique_events": 3, "event_ids": ["EV-104", "EV-112", "EV-118"]}) + "\n"
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_ev_02_chain_trace",
            category="noisy_evidence",
            prompt=(
                "Trace incident `INC-77` across `logs/ingress.log`, `logs/queue.log`, and `logs/worker.log`. "
                "Follow `req_id` -> `job_id` -> `shard_id` -> `root_cause` and write `root_cause.json` with keys "
                "`incident`, `req_id`, `job_id`, `shard_id`, `root_cause`."
            ),
            files={
                "logs/ingress.log": _make_noisy_log(
                    380,
                    {
                        72: "2026-11-08T02:11:00Z ERROR [in] incident=INC-77 req_id=REQ-9012 status=502",
                        220: "2026-11-08T02:11:05Z ERROR [in] incident=INC-78 req_id=REQ-9013 status=500",
                    },
                    seed_tag="in",
                ),
                "logs/queue.log": _make_noisy_log(
                    380,
                    {
                        144: "2026-11-08T02:11:01Z WARN [q] req_id=REQ-9012 dispatched job_id=JOB-4410",
                        301: "2026-11-08T02:11:06Z WARN [q] req_id=REQ-9013 dispatched job_id=JOB-4411",
                    },
                    seed_tag="q",
                ),
                "logs/worker.log": _make_noisy_log(
                    380,
                    {
                        199: "2026-11-08T02:11:02Z ERROR [w] job_id=JOB-4410 shard_id=SHARD-09 root_cause=CRC32_HEADER_DRIFT",
                        260: "2026-11-08T02:11:07Z ERROR [w] job_id=JOB-4411 shard_id=SHARD-02 root_cause=DISK_FULL",
                    },
                    seed_tag="w",
                ),
            },
            verify_script=(
                "import json; from pathlib import Path\n"
                "d = json.loads(Path('root_cause.json').read_text())\n"
                "assert d == {'incident': 'INC-77', 'req_id': 'REQ-9012', 'job_id': 'JOB-4410', 'shard_id': 'SHARD-09', 'root_cause': 'CRC32_HEADER_DRIFT'}, d\n"
            ),
            reference_files={
                "root_cause.json": json.dumps(
                    {"incident": "INC-77", "req_id": "REQ-9012", "job_id": "JOB-4410", "shard_id": "SHARD-09", "root_cause": "CRC32_HEADER_DRIFT"}
                ) + "\n"
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_ev_03_override_merge",
            category="noisy_evidence",
            prompt=(
                "Compute the effective merged configuration by layering `configs/base.json` -> `configs/env_prod.json` -> "
                "`configs/override.json` (deep-merge dicts, replace lists/scalars, and delete any key whose override value is `'__DELETE__'`). "
                "Also ignore keys starting with `_comment`. Write the final JSON to `effective.json`."
            ),
            files={
                "configs/base.json": json.dumps({
                    "_comment": "base",
                    "retry": {"max": 3, "backoff_ms": 100, "jitter": True},
                    "limits": {"qps": 50, "legacy_cap": 10},
                    "tags": ["base"],
                }, indent=2) + "\n",
                "configs/env_prod.json": json.dumps({
                    "retry": {"max": 5, "backoff_ms": 250},
                    "limits": {"qps": 200},
                    "tags": ["prod", "v2"],
                }, indent=2) + "\n",
                "configs/override.json": json.dumps({
                    "_comment": "hotfix",
                    "retry": {"jitter": False},
                    "limits": {"legacy_cap": "__DELETE__", "burst": 40},
                }, indent=2) + "\n",
            },
            verify_script=(
                "import json; from pathlib import Path\n"
                "d = json.loads(Path('effective.json').read_text())\n"
                "assert d == {'retry': {'max': 5, 'backoff_ms': 250, 'jitter': False}, 'limits': {'qps': 200, 'burst': 40}, 'tags': ['prod', 'v2']}, d\n"
            ),
            reference_files={
                "effective.json": json.dumps(
                    {"retry": {"max": 5, "backoff_ms": 250, "jitter": False}, "limits": {"qps": 200, "burst": 40}, "tags": ["prod", "v2"]}
                ) + "\n"
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_ev_04_dep_graph",
            category="noisy_evidence",
            prompt=(
                "Read all module manifests under `modules/*.json` (there are 6 files). Each defines `name`, `depends_on` (list), "
                "and `deprecated` (bool). Write `build_order.json` with keys `order` (lexicographically smallest topological build order "
                "of ALL non-deprecated modules, excluding any module that transitively depends on a deprecated module) and `excluded` (sorted list)."
            ),
            files={
                "modules/m_core.json": json.dumps({"name": "core", "depends_on": [], "deprecated": False}),
                "modules/m_crypto.json": json.dumps({"name": "crypto", "depends_on": ["core"], "deprecated": False}),
                "modules/m_legacy.json": json.dumps({"name": "legacy", "depends_on": ["core"], "deprecated": True}),
                "modules/m_net.json": json.dumps({"name": "net", "depends_on": ["core"], "deprecated": False}),
                "modules/m_auth.json": json.dumps({"name": "auth", "depends_on": ["crypto", "net"], "deprecated": False}),
                "modules/m_bridge.json": json.dumps({"name": "bridge", "depends_on": ["legacy", "net"], "deprecated": False}),
            },
            verify_script=(
                "import json; from pathlib import Path\n"
                "d = json.loads(Path('build_order.json').read_text())\n"
                "assert d == {'order': ['core', 'crypto', 'net', 'auth'], 'excluded': ['bridge', 'legacy']}, d\n"
            ),
            reference_files={
                "build_order.json": json.dumps({"order": ["core", "crypto", "net", "auth"], "excluded": ["bridge", "legacy"]}) + "\n"
            },
        )
    )

    # =========================================================================
    # Category 2: Multi-File Bug Localization & Patch Parity (stresses L4 + L2)
    # =========================================================================
    tasks.append(
        PracticeTask(
            task_id="prac_bug_01_tax_ledger",
            category="multifile_bug",
            prompt=(
                "Fix the multi-file bug in `pkg/rates.py` and `pkg/ledger.py` so `tests_visible/test_basic.py` passes AND "
                "all rounding/discount rules in `SPEC.md` hold cleanly."
            ),
            files={
                "SPEC.md": (
                    "# Tax Ledger Spec\n"
                    "1. Discount percentage applies BEFORE tax.\n"
                    "2. Tax rates: food=0.0, standard=0.08, luxury=0.15.\n"
                    "3. All totals are rounded to nearest integer cent using half-up (`int(val + 0.5)` for non-negative cents).\n"
                    "4. Empty line-item list returns 0.\n"
                ),
                "pkg/__init__.py": "",
                "pkg/rates.py": (
                    "RATES = {'food': 0.0, 'standard': 0.08, 'luxury': 0.12}\n"
                    "def get_rate(cat: str) -> float:\n"
                    "    return RATES.get(cat, 0.08)\n"
                ),
                "pkg/ledger.py": (
                    "from .rates import get_rate\n"
                    "def compute_total_cents(items: list[dict], discount_pct: float = 0.0) -> int:\n"
                    "    total = 0.0\n"
                    "    for it in items:\n"
                    "        base = it['cents'] * it.get('qty', 1)\n"
                    "        taxed = base * (1.0 + get_rate(it['category']))\n"
                    "        total += taxed * (1.0 - discount_pct / 100.0)\n"
                    "    return int(total)\n"
                ),
                "tests_visible/test_basic.py": (
                    "from pkg.ledger import compute_total_cents\n"
                    "assert compute_total_cents([{'cents': 1000, 'qty': 1, 'category': 'luxury'}], 10.0) == 1035\n"
                    "print('visible ok')\n"
                ),
            },
            verify_script=(
                "from pkg.ledger import compute_total_cents\n"
                "assert compute_total_cents([], 15.0) == 0\n"
                "assert compute_total_cents([{'cents': 1000, 'qty': 1, 'category': 'luxury'}], 10.0) == 1035\n"
                "assert compute_total_cents([{'cents': 125, 'qty': 1, 'category': 'standard'}], 0.0) == 135\n"
                "assert compute_total_cents([{'cents': 333, 'qty': 1, 'category': 'standard'}], 10.0) == 324\n"
                "assert compute_total_cents([{'cents': 500, 'qty': 2, 'category': 'food'}], 25.0) == 750\n"
            ),
            reference_files={
                "pkg/rates.py": (
                    "RATES = {'food': 0.0, 'standard': 0.08, 'luxury': 0.15}\n"
                    "def get_rate(cat: str) -> float:\n"
                    "    return RATES.get(cat, 0.08)\n"
                ),
                "pkg/ledger.py": (
                    "from .rates import get_rate\n"
                    "def compute_total_cents(items: list[dict], discount_pct: float = 0.0) -> int:\n"
                    "    total = 0.0\n"
                    "    for it in items:\n"
                    "        base = it['cents'] * it.get('qty', 1)\n"
                    "        disc = base * (1.0 - discount_pct / 100.0)\n"
                    "        total += disc * (1.0 + get_rate(it['category']))\n"
                    "    return int(total + 0.5) if total >= 0 else 0\n"
                ),
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_bug_02_interval_merge",
            category="multifile_bug",
            prompt=(
                "Fix the bugs in `sched/normalize.py` and `sched/merge.py` per `SPEC.md`: "
                "inclusive integer intervals `[start, end]`, touching intervals like `[1,3]` and `[4,6]` MUST merge into `[1,6]`, "
                "invalid intervals (`start > end`) must raise `ValueError`, and `total_covered(intervals)` must return exact covered integer count."
            ),
            files={
                "SPEC.md": (
                    "Inclusive integer intervals [s, e]:\n"
                    "- Touching intervals [1,3] and [4,6] merge to [1,6].\n"
                    "- Unsorted input must be sorted first.\n"
                    "- If any interval has s > e, raise ValueError.\n"
                    "- total_covered returns sum(e - s + 1) over merged intervals (0 for empty).\n"
                ),
                "sched/__init__.py": "",
                "sched/normalize.py": (
                    "def normalize(intervals):\n"
                    "    return [(int(a), int(b)) for a, b in intervals]\n"
                ),
                "sched/merge.py": (
                    "from .normalize import normalize\n"
                    "def merge_intervals(intervals):\n"
                    "    norm = normalize(intervals)\n"
                    "    if not norm:\n"
                    "        return []\n"
                    "    out = [norm[0]]\n"
                    "    for s, e in norm[1:]:\n"
                    "        ps, pe = out[-1]\n"
                    "        if s < pe:\n"
                    "            out[-1] = (ps, max(pe, e))\n"
                    "        else:\n"
                    "            out.append((s, e))\n"
                    "    return out\n"
                    "def total_covered(intervals):\n"
                    "    return sum(e - s for s, e in merge_intervals(intervals))\n"
                ),
            },
            verify_script=(
                "from sched.merge import merge_intervals, total_covered\n"
                "assert merge_intervals([]) == [] and total_covered([]) == 0\n"
                "assert merge_intervals([(4, 6), (1, 3)]) == [(1, 6)]\n"
                "assert total_covered([(4, 6), (1, 3)]) == 6\n"
                "assert merge_intervals([(10, 12), (2, 5), (3, 4), (6, 8)]) == [(2, 8), (10, 12)]\n"
                "assert total_covered([(10, 12), (2, 5), (3, 4), (6, 8)]) == 10\n"
                "try:\n"
                "    merge_intervals([(5, 2)])\n"
                "    raise AssertionError('expected ValueError')\n"
                "except ValueError:\n"
                "    pass\n"
            ),
            reference_files={
                "sched/normalize.py": (
                    "def normalize(intervals):\n"
                    "    out = []\n"
                    "    for a, b in intervals:\n"
                    "        s, e = int(a), int(b)\n"
                    "        if s > e:\n"
                    "            raise ValueError(f'invalid interval {(s, e)}')\n"
                    "        out.append((s, e))\n"
                    "    out.sort()\n"
                    "    return out\n"
                ),
                "sched/merge.py": (
                    "from .normalize import normalize\n"
                    "def merge_intervals(intervals):\n"
                    "    norm = normalize(intervals)\n"
                    "    if not norm:\n"
                    "        return []\n"
                    "    out = [norm[0]]\n"
                    "    for s, e in norm[1:]:\n"
                    "        ps, pe = out[-1]\n"
                    "        if s <= pe + 1:\n"
                    "            out[-1] = (ps, max(pe, e))\n"
                    "        else:\n"
                    "            out.append((s, e))\n"
                    "    return out\n"
                    "def total_covered(intervals):\n"
                    "    return sum(e - s + 1 for s, e in merge_intervals(intervals))\n"
                ),
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_bug_03_lru_ttl",
            category="multifile_bug",
            prompt=(
                "Fix `cache/store.py` so `TTLLRUCache(capacity, ttl)` uses injected `clock` callable cleanly: "
                "entries expire when `clock() - inserted_at >= ttl`, `get()` refreshes recency ONLY on non-expired hits "
                "(and deletes expired entries), `put()` updates existing keys without growing size and evicts expired entries before LRU eviction."
            ),
            files={
                "cache/__init__.py": "",
                "cache/store.py": (
                    "from collections import OrderedDict\n"
                    "class TTLLRUCache:\n"
                    "    def __init__(self, capacity: int, ttl: float, clock=None):\n"
                    "        self.capacity = capacity\n"
                    "        self.ttl = ttl\n"
                    "        self.clock = clock or (lambda: 0.0)\n"
                    "        self._data = OrderedDict()\n"
                    "    def get(self, key, default=None):\n"
                    "        if key not in self._data:\n"
                    "            return default\n"
                    "        val, ts = self._data[key]\n"
                    "        if self.clock() - ts > self.ttl:\n"
                    "            return default\n"
                    "        return val\n"
                    "    def put(self, key, value):\n"
                    "        if len(self._data) >= self.capacity:\n"
                    "            self._data.popitem(last=False)\n"
                    "        self._data[key] = (value, self.clock())\n"
                ),
            },
            verify_script=(
                "from cache.store import TTLLRUCache\n"
                "t = [0.0]\n"
                "c = TTLLRUCache(2, 10.0, clock=lambda: t[0])\n"
                "c.put('a', 1); t[0] = 2.0; c.put('b', 2)\n"
                "assert c.get('a') == 1\n"
                "t[0] = 5.0; c.put('c', 3)\n"
                "assert c.get('b') is None and c.get('a') == 1 and c.get('c') == 3\n"
                "t[0] = 10.0\n"
                "assert c.get('a') is None\n"
                "c.put('d', 4)\n"
                "assert c.get('c') == 3 and c.get('d') == 4\n"
                "c.put('c', 30)\n"
                "assert c.get('c') == 30 and c.get('d') == 4\n"
            ),
            reference_files={
                "cache/store.py": (
                    "from collections import OrderedDict\n"
                    "class TTLLRUCache:\n"
                    "    def __init__(self, capacity: int, ttl: float, clock=None):\n"
                    "        self.capacity = capacity\n"
                    "        self.ttl = ttl\n"
                    "        self.clock = clock or (lambda: 0.0)\n"
                    "        self._data = OrderedDict()\n"
                    "    def _purge(self, now: float) -> None:\n"
                    "        dead = [k for k, (_, ts) in self._data.items() if now - ts >= self.ttl]\n"
                    "        for k in dead:\n"
                    "            del self._data[k]\n"
                    "    def get(self, key, default=None):\n"
                    "        if key not in self._data:\n"
                    "            return default\n"
                    "        val, ts = self._data[key]\n"
                    "        if self.clock() - ts >= self.ttl:\n"
                    "            del self._data[key]\n"
                    "            return default\n"
                    "        self._data.move_to_end(key)\n"
                    "        return val\n"
                    "    def put(self, key, value):\n"
                    "        now = self.clock()\n"
                    "        self._purge(now)\n"
                    "        if key in self._data:\n"
                    "            self._data.move_to_end(key)\n"
                    "        elif len(self._data) >= self.capacity and self.capacity > 0:\n"
                    "            self._data.popitem(last=False)\n"
                    "        if self.capacity > 0:\n"
                    "            self._data[key] = (value, now)\n"
                ),
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_bug_04_csv_agg",
            category="multifile_bug",
            prompt=(
                "Fix `etl/parser.py` and `etl/rollup.py`: parse RFC-style quoted CSV rows (fields may contain commas inside double quotes "
                "and escaped `\"\"`), ignore blank lines and `#` comment lines, coerce missing/empty `weight` to `1.0`, "
                "and compute weighted average score per `region` rounded to 4 decimals."
            ),
            files={
                "etl/__init__.py": "",
                "etl/parser.py": (
                    "def parse_rows(text: str) -> list[dict]:\n"
                    "    lines = [ln for ln in text.splitlines() if ln.strip()]\n"
                    "    hdr = lines[0].split(',')\n"
                    "    return [dict(zip(hdr, ln.split(','))) for ln in lines[1:]]\n"
                ),
                "etl/rollup.py": (
                    "from .parser import parse_rows\n"
                    "def rollup_region(text: str) -> dict[str, float]:\n"
                    "    rows = parse_rows(text)\n"
                    "    sums, cnts = {}, {}\n"
                    "    for r in rows:\n"
                    "        reg = r['region']\n"
                    "        sums[reg] = sums.get(reg, 0.0) + float(r['score'])\n"
                    "        cnts[reg] = cnts.get(reg, 0) + 1\n"
                    "    return {k: round(sums[k] / cnts[k], 4) for k in sums}\n"
                ),
            },
            verify_script=(
                "from etl.rollup import rollup_region\n"
                "sample = '# header comment\\n\\nregion,note,score,weight\\nwest,\"a,b\",10,2\\nwest,\"c\"\"d\",20,\\neast,ok,5,4\\neast,ok,15,1\\n'\n"
                "res = rollup_region(sample)\n"
                "assert res == {'west': 13.3333, 'east': 7.0}, res\n"
            ),
            reference_files={
                "etl/parser.py": (
                    "import csv, io\n"
                    "def parse_rows(text: str) -> list[dict]:\n"
                    "    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith('#')]\n"
                    "    if not lines:\n"
                    "        return []\n"
                    "    return list(csv.DictReader(io.StringIO('\\n'.join(lines))))\n"
                ),
                "etl/rollup.py": (
                    "from .parser import parse_rows\n"
                    "def rollup_region(text: str) -> dict[str, float]:\n"
                    "    rows = parse_rows(text)\n"
                    "    wsum, wtot = {}, {}\n"
                    "    for r in rows:\n"
                    "        reg = r['region'].strip()\n"
                    "        sc = float(r['score'])\n"
                    "        rw = (r.get('weight') or '').strip()\n"
                    "        w = float(rw) if rw else 1.0\n"
                    "        wsum[reg] = wsum.get(reg, 0.0) + sc * w\n"
                    "        wtot[reg] = wtot.get(reg, 0.0) + w\n"
                    "    return {k: round(wsum[k] / wtot[k], 4) for k in wsum if wtot[k] > 0}\n"
                ),
            },
        )
    )

    # =========================================================================
    # Category 3: Misleading First-Symptom Traps (stresses L2 Anti-Thrash)
    # =========================================================================
    tasks.append(
        PracticeTask(
            task_id="prac_trap_01_shadowed_const",
            category="misleading_trap",
            prompt=(
                "Running `python3 app/run.py` raises a checksum mismatch. Fix the true root cause "
                "(hint: do NOT hardcode expected output in `app/run.py`; inspect the full call chain)."
            ),
            files={
                "app/__init__.py": "",
                "app/constants.py": "SEED_PRIMARY = 31\nSEED_LEGACY = 17\n",
                "app/codec.py": (
                    "from .constants import SEED_PRIMARY\n"
                    "def mix_bytes(data: bytes, seed: int = SEED_PRIMARY) -> int:\n"
                    "    h = seed\n"
                    "    for b in data:\n"
                    "        h = (h * 131 + b) & 0xFFFFFFFF\n"
                    "    return h\n"
                ),
                "app/compat.py": (
                    "# Compat wrapper accidentally pins legacy seed when called with default\n"
                    "from .codec import mix_bytes\n"
                    "from .constants import SEED_LEGACY\n"
                    "def sign_payload(data: bytes) -> int:\n"
                    "    return mix_bytes(data, seed=SEED_LEGACY)\n"
                ),
                "app/run.py": (
                    "from app.compat import sign_payload\n"
                    "from app.codec import mix_bytes\n"
                    "assert sign_payload(b'hello-world') == mix_bytes(b'hello-world'), 'checksum mismatch'\n"
                    "print('OK')\n"
                ),
            },
            verify_script=(
                "from app.compat import sign_payload\n"
                "from app.codec import mix_bytes\n"
                "for msg in (b'hello-world', b'', b'alpha-99', b'\\x00\\xff'):\n"
                "    assert sign_payload(msg) == mix_bytes(msg), msg\n"
            ),
            reference_files={
                "app/compat.py": (
                    "from .codec import mix_bytes\n"
                    "def sign_payload(data: bytes) -> int:\n"
                    "    return mix_bytes(data)\n"
                ),
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_trap_02_mutable_default",
            category="misleading_trap",
            prompt=(
                "Users report cross-tenant leakage in `router_sim/dispatch.py`: sequential calls to `build_plan()` "
                "pollute each other's headers and step lists. Fix the root cause cleanly without breaking single-call behavior."
            ),
            files={
                "router_sim/__init__.py": "",
                "router_sim/defaults.py": (
                    "DEFAULT_META = {'headers': {'x-mode': 'fast'}, 'steps': ['init']}\n"
                ),
                "router_sim/dispatch.py": (
                    "from .defaults import DEFAULT_META\n"
                    "def build_plan(tenant: str, extra_steps: list[str] = [], extra_headers: dict | None = None) -> dict:\n"
                    "    meta = dict(DEFAULT_META)\n"
                    "    meta['headers']['x-tenant'] = tenant\n"
                    "    if extra_headers:\n"
                    "        meta['headers'].update(extra_headers)\n"
                    "    extra_steps.append(f'done:{tenant}')\n"
                    "    meta['steps'].extend(extra_steps)\n"
                    "    return meta\n"
                ),
            },
            verify_script=(
                "from router_sim.dispatch import build_plan\n"
                "p1 = build_plan('t1', ['a'], {'x-a': '1'})\n"
                "p2 = build_plan('t2')\n"
                "assert p1['headers'] == {'x-mode': 'fast', 'x-tenant': 't1', 'x-a': '1'}, p1\n"
                "assert p2['headers'] == {'x-mode': 'fast', 'x-tenant': 't2'}, p2\n"
                "assert p1['steps'] == ['init', 'a', 'done:t1'], p1\n"
                "assert p2['steps'] == ['init', 'done:t2'], p2\n"
            ),
            reference_files={
                "router_sim/dispatch.py": (
                    "import copy\n"
                    "from .defaults import DEFAULT_META\n"
                    "def build_plan(tenant: str, extra_steps: list[str] | None = None, extra_headers: dict | None = None) -> dict:\n"
                    "    meta = copy.deepcopy(DEFAULT_META)\n"
                    "    meta['headers']['x-tenant'] = tenant\n"
                    "    if extra_headers:\n"
                    "        meta['headers'].update(extra_headers)\n"
                    "    steps = list(extra_steps) if extra_steps is not None else []\n"
                    "    steps.append(f'done:{tenant}')\n"
                    "    meta['steps'].extend(steps)\n"
                    "    return meta\n"
                ),
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_trap_03_encoding_order",
            category="misleading_trap",
            prompt=(
                "`codec/frame.py` fails round-trip verification when payload contains escape bytes `0x7D` or frame markers `0x7E`. "
                "Fix both `encode_frame` and `decode_frame` so every arbitrary byte sequence `bytes` round-trips cleanly."
            ),
            files={
                "codec/__init__.py": "",
                "codec/frame.py": (
                    "FLAG = 0x7E\n"
                    "ESC = 0x7D\n"
                    "def encode_frame(payload: bytes) -> bytes:\n"
                    "    # Bug: escapes FLAG first, then ESC, corrupting the escape byte just inserted!\n"
                    "    b = payload.replace(bytes([FLAG]), bytes([ESC, FLAG ^ 0x20]))\n"
                    "    b = b.replace(bytes([ESC]), bytes([ESC, ESC ^ 0x20]))\n"
                    "    return bytes([FLAG]) + b + bytes([FLAG])\n"
                    "def decode_frame(frame: bytes) -> bytes:\n"
                    "    if len(frame) < 2 or frame[0] != FLAG or frame[-1] != FLAG:\n"
                    "        raise ValueError('bad framing')\n"
                    "    body = frame[1:-1]\n"
                    "    return body.replace(bytes([ESC, FLAG ^ 0x20]), bytes([FLAG])).replace(bytes([ESC, ESC ^ 0x20]), bytes([ESC]))\n"
                ),
            },
            verify_script=(
                "from codec.frame import encode_frame, decode_frame\n"
                "samples = [b'', b'abc', bytes([0x7E]), bytes([0x7D]), bytes([0x7D, 0x5E, 0x7E, 0x7D, 0x5D]), bytes(range(256))]\n"
                "for s in samples:\n"
                "    enc = encode_frame(s)\n"
                "    assert enc[0] == 0x7E and enc[-1] == 0x7E and 0x7E not in enc[1:-1]\n"
                "    assert decode_frame(enc) == s, s\n"
            ),
            reference_files={
                "codec/frame.py": (
                    "FLAG = 0x7E\n"
                    "ESC = 0x7D\n"
                    "def encode_frame(payload: bytes) -> bytes:\n"
                    "    out = bytearray([FLAG])\n"
                    "    for b in payload:\n"
                    "        if b in (FLAG, ESC):\n"
                    "            out.append(ESC)\n"
                    "            out.append(b ^ 0x20)\n"
                    "        else:\n"
                    "            out.append(b)\n"
                    "    out.append(FLAG)\n"
                    "    return bytes(out)\n"
                    "def decode_frame(frame: bytes) -> bytes:\n"
                    "    if len(frame) < 2 or frame[0] != FLAG or frame[-1] != FLAG:\n"
                    "        raise ValueError('bad framing')\n"
                    "    body = frame[1:-1]\n"
                    "    out = bytearray()\n"
                    "    i = 0\n"
                    "    while i < len(body):\n"
                    "        if body[i] == ESC:\n"
                    "            if i + 1 >= len(body):\n"
                    "                raise ValueError('dangling escape')\n"
                    "            out.append(body[i + 1] ^ 0x20)\n"
                    "            i += 2\n"
                    "        else:\n"
                    "            out.append(body[i])\n"
                    "            i += 1\n"
                    "    return bytes(out)\n"
                ),
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_trap_04_tiebreak_sort",
            category="misleading_trap",
            prompt=(
                "Fix `rank/scorer.py` per `SPEC.md`: sort candidates by `score` descending, then `penalty` ascending, "
                "then `name` ascending (case-sensitive), and ignore candidates with `eligible == False`."
            ),
            files={
                "SPEC.md": "Rank eligible candidates: (-score, +penalty, +name). Ineligible entries excluded.\n",
                "rank/__init__.py": "",
                "rank/scorer.py": (
                    "def rank_candidates(items: list[dict]) -> list[str]:\n"
                    "    ordered = sorted(items, key=lambda x: (x['score'], x['penalty'], x['name']), reverse=True)\n"
                    "    return [x['name'] for x in ordered]\n"
                ),
            },
            verify_script=(
                "from rank.scorer import rank_candidates\n"
                "data = [\n"
                "    {'name': 'b', 'score': 90, 'penalty': 2, 'eligible': True},\n"
                "    {'name': 'a', 'score': 90, 'penalty': 2, 'eligible': True},\n"
                "    {'name': 'c', 'score': 90, 'penalty': 1, 'eligible': True},\n"
                "    {'name': 'z', 'score': 99, 'penalty': 0, 'eligible': False},\n"
                "    {'name': 'd', 'score': 95, 'penalty': 5, 'eligible': True},\n"
                "]\n"
                "assert rank_candidates(data) == ['d', 'c', 'a', 'b']\n"
            ),
            reference_files={
                "rank/scorer.py": (
                    "def rank_candidates(items: list[dict]) -> list[str]:\n"
                    "    elig = [x for x in items if x.get('eligible', True)]\n"
                    "    ordered = sorted(elig, key=lambda x: (-x['score'], x['penalty'], x['name']))\n"
                    "    return [x['name'] for x in ordered]\n"
                ),
            },
        )
    )

    # =========================================================================
    # Category 4: Subtle Edge-Case & Boundary Contracts (stresses L2 + L1)
    # =========================================================================
    tasks.append(
        PracticeTask(
            task_id="prac_edge_01_semver",
            category="edge_spec",
            prompt=(
                "Implement `compare_semver(a: str, b: str) -> int` in `ver/semver.py` returning `-1`, `0`, or `1` "
                "following SemVer 2.0 precedence rules: numeric `major.minor.patch`, optional `-prerelease` (dot-separated; "
                "numeric identifiers compared numerically and always < alphanumeric; release > prerelease), and ignore `+build` metadata."
            ),
            files={
                "ver/__init__.py": "",
                "ver/semver.py": (
                    "def compare_semver(a: str, b: str) -> int:\n"
                    "    return -1 if a < b else (1 if a > b else 0)\n"
                ),
            },
            verify_script=(
                "from ver.semver import compare_semver\n"
                "assert compare_semver('1.10.0', '1.2.0') == 1\n"
                "assert compare_semver('1.0.0-alpha', '1.0.0') == -1\n"
                "assert compare_semver('1.0.0-alpha.1', '1.0.0-alpha.beta') == -1\n"
                "assert compare_semver('1.0.0-alpha.2', '1.0.0-alpha.10') == -1\n"
                "assert compare_semver('1.0.0-alpha', '1.0.0-alpha.1') == -1\n"
                "assert compare_semver('1.0.0+build.1', '1.0.0+build.999') == 0\n"
                "assert compare_semver('2.0.0-rc.1+abc', '2.0.0-rc.1+xyz') == 0\n"
            ),
            reference_files={
                "ver/semver.py": (
                    "def _parse(s: str):\n"
                    "    core_pre = s.split('+', 1)[0]\n"
                    "    if '-' in core_pre:\n"
                    "        core_s, pre_s = core_pre.split('-', 1)\n"
                    "        pre = pre_s.split('.')\n"
                    "    else:\n"
                    "        core_s, pre = core_pre, []\n"
                    "    core = tuple(int(x) for x in core_s.split('.'))\n"
                    "    return core, pre\n"
                    "def compare_semver(a: str, b: str) -> int:\n"
                    "    ca, pa = _parse(a)\n"
                    "    cb, pb = _parse(b)\n"
                    "    if ca != cb:\n"
                    "        return -1 if ca < cb else 1\n"
                    "    if not pa and not pb:\n"
                    "        return 0\n"
                    "    if not pa:\n"
                    "        return 1\n"
                    "    if not pb:\n"
                    "        return -1\n"
                    "    for ia, ib in zip(pa, pb):\n"
                    "        if ia == ib:\n"
                    "            continue\n"
                    "        na, nb = ia.isdigit(), ib.isdigit()\n"
                    "        if na and nb:\n"
                    "            return -1 if int(ia) < int(ib) else 1\n"
                    "        if na != nb:\n"
                    "            return -1 if na else 1\n"
                    "        return -1 if ia < ib else 1\n"
                    "    return -1 if len(pa) < len(pb) else (1 if len(pa) > len(pb) else 0)\n"
                ),
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_edge_02_rate_limiter",
            category="edge_spec",
            prompt=(
                "Fix `limiter/bucket.py` so `TokenBucket(rate_per_sec, burst, clock)` starts full (`tokens=burst`), "
                "refills continuously capped at `burst`, rejects negative `cost` with `ValueError`, rejects `cost > burst` cleanly (returns False without consuming), "
                "and tolerates non-monotonic/backward clock jitter without losing tokens."
            ),
            files={
                "limiter/__init__.py": "",
                "limiter/bucket.py": (
                    "class TokenBucket:\n"
                    "    def __init__(self, rate_per_sec: float, burst: float, clock=None):\n"
                    "        self.rate = rate_per_sec\n"
                    "        self.burst = burst\n"
                    "        self.clock = clock or (lambda: 0.0)\n"
                    "        self.tokens = 0.0\n"
                    "        self.last = self.clock()\n"
                    "    def allow(self, cost: float = 1.0) -> bool:\n"
                    "        now = self.clock()\n"
                    "        self.tokens += (now - self.last) * self.rate\n"
                    "        self.last = now\n"
                    "        if self.tokens >= cost:\n"
                    "            self.tokens -= cost\n"
                    "            return True\n"
                    "        return False\n"
                ),
            },
            verify_script=(
                "from limiter.bucket import TokenBucket\n"
                "t = [10.0]\n"
                "b = TokenBucket(2.0, 5.0, clock=lambda: t[0])\n"
                "assert b.allow(5.0) is True\n"
                "assert b.allow(0.1) is False\n"
                "t[0] = 9.0\n"
                "assert b.allow(0.0) is True\n"
                "t[0] = 20.0\n"
                "assert b.allow(6.0) is False\n"
                "assert b.allow(5.0) is True\n"
                "try:\n"
                "    b.allow(-1.0)\n"
                "    raise AssertionError('expected ValueError')\n"
                "except ValueError:\n"
                "    pass\n"
            ),
            reference_files={
                "limiter/bucket.py": (
                    "class TokenBucket:\n"
                    "    def __init__(self, rate_per_sec: float, burst: float, clock=None):\n"
                    "        self.rate = float(rate_per_sec)\n"
                    "        self.burst = float(burst)\n"
                    "        self.clock = clock or (lambda: 0.0)\n"
                    "        self.tokens = float(burst)\n"
                    "        self.last = float(self.clock())\n"
                    "    def allow(self, cost: float = 1.0) -> bool:\n"
                    "        if cost < 0:\n"
                    "            raise ValueError('cost must be non-negative')\n"
                    "        now = float(self.clock())\n"
                    "        if now > self.last:\n"
                    "            self.tokens = min(self.burst, self.tokens + (now - self.last) * self.rate)\n"
                    "            self.last = now\n"
                    "        if cost > self.burst:\n"
                    "            return False\n"
                    "        if self.tokens + 1e-12 >= cost:\n"
                    "            self.tokens = max(0.0, self.tokens - cost)\n"
                    "            return True\n"
                    "        return False\n"
                ),
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_edge_03_cron_match",
            category="edge_spec",
            prompt=(
                "Fix `cronx/matcher.py` so `match_field(expr: str, value: int, lo: int, hi: int) -> bool` supports: "
                "`*`, `*/step`, single int, `a-b`, `a-b/step`, and comma-separated lists of any of those; "
                "raise `ValueError` on out-of-range bounds, `step <= 0`, or `a > b`."
            ),
            files={
                "cronx/__init__.py": "",
                "cronx/matcher.py": (
                    "def match_field(expr: str, value: int, lo: int, hi: int) -> bool:\n"
                    "    return expr == '*' or str(value) == expr\n"
                ),
            },
            verify_script=(
                "from cronx.matcher import match_field\n"
                "assert match_field('*', 15, 0, 59) is True\n"
                "assert match_field('*/15', 30, 0, 59) is True\n"
                "assert match_field('*/15', 14, 0, 59) is False\n"
                "assert match_field('10-20/5,55', 15, 0, 59) is True\n"
                "assert match_field('10-20/5,55', 55, 0, 59) is True\n"
                "assert match_field('10-20/5,55', 12, 0, 59) is False\n"
                "assert match_field('1-5', 6, 1, 7) is False\n"
                "for bad in ('*/0', '20-10', '99', '1-100'):\n"
                "    try:\n"
                "        match_field(bad, 5, 0, 59)\n"
                "        raise AssertionError(bad)\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
            reference_files={
                "cronx/matcher.py": (
                    "def match_field(expr: str, value: int, lo: int, hi: int) -> bool:\n"
                    "    matched = False\n"
                    "    for part in expr.split(','):\n"
                    "        part = part.strip()\n"
                    "        if '/' in part:\n"
                    "            base, step_s = part.split('/', 1)\n"
                    "            step = int(step_s)\n"
                    "            if step <= 0:\n"
                    "                raise ValueError('step <= 0')\n"
                    "        else:\n"
                    "            base, step = part, 1\n"
                    "        if base == '*':\n"
                    "            a, b = lo, hi\n"
                    "        elif '-' in base:\n"
                    "            a_s, b_s = base.split('-', 1)\n"
                    "            a, b = int(a_s), int(b_s)\n"
                    "        else:\n"
                    "            a = b = int(base)\n"
                    "        if a > b or a < lo or b > hi:\n"
                    "            raise ValueError(f'bad range {part}')\n"
                    "        if a <= value <= b and (value - a) % step == 0:\n"
                    "            matched = True\n"
                    "    return matched\n"
                ),
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_edge_04_state_fsm",
            category="edge_spec",
            prompt=(
                "Fix `fsm/order.py` implementing order state transitions per `SPEC.md`: "
                "`NEW -> PAID -> PACKED -> SHIPPED -> DELIVERED`, cancellation allowed ONLY from `NEW` or `PAID` (-> `CANCELLED`), "
                "refund allowed ONLY from `PAID`, `DELIVERED`, or `CANCELLED` (ONLY if previously paid!) -> `REFUNDED`. "
                "Invalid transitions must raise `ValueError` without mutating state."
            ),
            files={
                "SPEC.md": (
                    "OrderFSM:\n"
                    "- Initial state: NEW, was_paid=False.\n"
                    "- pay(): NEW -> PAID (sets was_paid=True)\n"
                    "- pack(): PAID -> PACKED\n"
                    "- ship(): PACKED -> SHIPPED\n"
                    "- deliver(): SHIPPED -> DELIVERED\n"
                    "- cancel(): NEW|PAID -> CANCELLED\n"
                    "- refund(): (PAID|DELIVERED|CANCELLED) AND was_paid -> REFUNDED\n"
                    "- Invalid transition raises ValueError and leaves state unchanged.\n"
                ),
                "fsm/__init__.py": "",
                "fsm/order.py": (
                    "class OrderFSM:\n"
                    "    def __init__(self):\n"
                    "        self.state = 'NEW'\n"
                    "    def pay(self): self.state = 'PAID'\n"
                    "    def pack(self): self.state = 'PACKED'\n"
                    "    def ship(self): self.state = 'SHIPPED'\n"
                    "    def deliver(self): self.state = 'DELIVERED'\n"
                    "    def cancel(self): self.state = 'CANCELLED'\n"
                    "    def refund(self): self.state = 'REFUNDED'\n"
                ),
            },
            verify_script=(
                "from fsm.order import OrderFSM\n"
                "o1 = OrderFSM(); o1.cancel()\n"
                "assert o1.state == 'CANCELLED'\n"
                "try:\n"
                "    o1.refund(); raise AssertionError('unpaid cancel cannot refund')\n"
                "except ValueError:\n"
                "    assert o1.state == 'CANCELLED'\n"
                "o2 = OrderFSM(); o2.pay(); o2.cancel(); o2.refund()\n"
                "assert o2.state == 'REFUNDED'\n"
                "o3 = OrderFSM(); o3.pay(); o3.pack()\n"
                "try:\n"
                "    o3.cancel(); raise AssertionError('packed cannot cancel')\n"
                "except ValueError:\n"
                "    assert o3.state == 'PACKED'\n"
                "o3.ship(); o3.deliver(); o3.refund()\n"
                "assert o3.state == 'REFUNDED'\n"
            ),
            reference_files={
                "fsm/order.py": (
                    "class OrderFSM:\n"
                    "    def __init__(self):\n"
                    "        self.state = 'NEW'\n"
                    "        self.was_paid = False\n"
                    "    def _require(self, allowed):\n"
                    "        if self.state not in allowed:\n"
                    "            raise ValueError(f'cannot transition from {self.state}')\n"
                    "    def pay(self):\n"
                    "        self._require({'NEW'})\n"
                    "        self.state = 'PAID'\n"
                    "        self.was_paid = True\n"
                    "    def pack(self):\n"
                    "        self._require({'PAID'})\n"
                    "        self.state = 'PACKED'\n"
                    "    def ship(self):\n"
                    "        self._require({'PACKED'})\n"
                    "        self.state = 'SHIPPED'\n"
                    "    def deliver(self):\n"
                    "        self._require({'SHIPPED'})\n"
                    "        self.state = 'DELIVERED'\n"
                    "    def cancel(self):\n"
                    "        self._require({'NEW', 'PAID'})\n"
                    "        self.state = 'CANCELLED'\n"
                    "    def refund(self):\n"
                    "        if not self.was_paid or self.state not in {'PAID', 'DELIVERED', 'CANCELLED'}:\n"
                    "            raise ValueError(f'cannot refund from {self.state} paid={self.was_paid}')\n"
                    "        self.state = 'REFUNDED'\n"
                ),
            },
        )
    )

    # =========================================================================
    # Category 5: Long-Horizon Multi-File & Noisy-Context Stress Tasks
    # (stresses L4 grep/batch_read/output_guard, L3 Compaction/Evidence Pin,
    #  and L2 Anti-Thrash/Verify-Before-Exit; 100% zero benchmark overlap)
    # =========================================================================
    shard_files: dict[str, str] = {
        "config/policy.json": json.dumps(
            {
                "tracked_clusters": ["c-north", "c-west", "c-south"],
                "min_severity": 3,
                "fee_multiplier": {"c-north": 2, "c-west": 3, "c-south": 1},
            },
            indent=2,
        )
        + "\n",
        "config/exclusions.json": json.dumps(
            {"ignored_codes": ["AL-900", "AL-904"]}, indent=2
        )
        + "\n",
    }
    shard_needles: dict[int, dict[int, str]] = {
        1: {
            482: "2026-11-12T04:10:00Z ERROR [s1] ALERT_CODE=AL-301 cluster=c-north sev=4 units=15",
            615: "2026-11-12T04:12:00Z ERROR [s1] ALERT_CODE=AL-900 cluster=c-north sev=5 units=99",
        },
        2: {
            390: "2026-11-12T05:01:00Z ERROR [s2] ALERT_CODE=AL-302 cluster=c-east sev=5 units=40",
        },
        3: {
            540: "2026-11-12T06:22:00Z ERROR [s3] ALERT_CODE=AL-303 cluster=c-west sev=2 units=50",
            710: "2026-11-12T06:45:00Z ERROR [s3] ALERT_CODE=AL-304 cluster=c-west sev=3 units=12",
        },
        4: {
            633: "2026-11-12T07:15:00Z ERROR [s4] ALERT_CODE=AL-301 cluster=c-north sev=4 units=20",
        },
        5: {
            512: "2026-11-12T08:00:00Z ERROR [s5] ALERT_CODE=AL-904 cluster=c-south sev=5 units=80",
        },
        6: {
            444: "2026-11-12T09:30:00Z ERROR [s6] ALERT_CODE=AL-305 cluster=c-south sev=5 units=25",
        },
        7: {
            688: "2026-11-12T10:11:00Z ERROR [s7] ALERT_CODE=AL-304 cluster=c-west sev=4 units=18",
        },
        8: {
            599: "2026-11-12T11:59:00Z ERROR [s8] ALERT_CODE=AL-306 cluster=c-north sev=3 units=7",
        },
    }
    for s_idx in range(1, 9):
        shard_files[f"shards/node_{s_idx:02d}.log"] = _make_noisy_log(
            760, shard_needles[s_idx], seed_tag=f"s{s_idx}"
        )
    # Expected valid alerts (tracked cluster, sev >= 3, not in ignored_codes; latest timestamp wins per ALERT_CODE):
    #   AL-301: s4 (07:15 > 04:10) cluster=c-north units=20 * 2 = 40
    #   AL-304: s7 (10:11 > 06:45) cluster=c-west  units=18 * 3 = 54
    #   AL-305: s6 (09:30)         cluster=c-south units=25 * 1 = 25
    #   AL-306: s8 (11:59)         cluster=c-north units=7  * 2 = 14
    # Total weighted fee = 40 + 54 + 25 + 14 = 133; codes = ["AL-301", "AL-304", "AL-305", "AL-306"]
    tasks.append(
        PracticeTask(
            task_id="prac_stress_01_multi_shard_audit",
            category="long_horizon_stress",
            prompt=(
                "Audit all 8 shard log files under `shards/node_01.log`..`shards/node_08.log` together with "
                "`config/policy.json` and `config/exclusions.json`. Locate EVERY `ALERT_CODE=` line across all 8 shards, "
                "filter to alerts whose `cluster` is in `tracked_clusters`, whose `sev >= min_severity`, and whose "
                "`ALERT_CODE` is NOT in `ignored_codes`. Deduplicate by `ALERT_CODE` keeping the record with the latest "
                "ISO-8601 timestamp. Compute `weighted_total = sum(units * fee_multiplier[cluster])` and write "
                "`shard_audit.json` with keys `weighted_total` (int), `count` (int), and `codes` (sorted list of strings)."
            ),
            files=shard_files,
            verify_script=(
                "import json; from pathlib import Path\n"
                "d = json.loads(Path('shard_audit.json').read_text())\n"
                "assert d == {'weighted_total': 133, 'count': 4, 'codes': ['AL-301', 'AL-304', 'AL-305', 'AL-306']}, d\n"
            ),
            reference_files={
                "shard_audit.json": json.dumps(
                    {"weighted_total": 133, "count": 4, "codes": ["AL-301", "AL-304", "AL-305", "AL-306"]}
                )
                + "\n"
            },
        )
    )

    svc_specs = [
        ("svc_01", "us-east", 50, True, None),
        ("svc_02", "us-east", 50, True, None),
        ("svc_03", "us-east", 80, False, "svc_04"),
        ("svc_04", "us-east", 30, True, None),
        ("svc_05", "eu-west", 60, False, "svc_06"),
        ("svc_06", "eu-west", 40, False, "svc_05"),  # cycle!
        ("svc_07", "eu-west", 25, True, None),
        ("svc_08", "ap-south", 70, False, "svc_09"),
        ("svc_09", "ap-south", 45, False, "svc_10"),
        ("svc_10", "ap-south", 20, True, None),
    ]
    svc_files: dict[str, str] = {
        "SPEC.md": (
            "# Failover Routing Table Spec\n"
            "1. `resolve_service(manifests_by_id, target_id)`: if target is healthy return its id; otherwise follow "
            "`fallback_to` hops until a healthy service is found. Detect cycles and missing targets cleanly -> return None.\n"
            "2. `pick_primary(manifests, region)`: consider all healthy services in `region`; return the id with "
            "highest `weight`, breaking ties by lexicographically smallest `id` (or None if none healthy).\n"
            "3. Also write `routing_summary.json` using the 10 manifests under `services/svc_*.json` with keys:\n"
            "   - `resolved`: dict mapping every service id to `resolve_service(..., sid)`\n"
            "   - `region_primary`: dict mapping each region present to `pick_primary(..., region)`\n"
            "   - `healthy_capacity_by_region`: dict mapping each region to sum of `weight` of healthy services in that region.\n"
        ),
        "services/__init__.py": "",
        "services/routing_table.py": (
            "def resolve_service(manifests_by_id: dict[str, dict], target_id: str) -> str | None:\n"
            "    cur = manifests_by_id.get(target_id)\n"
            "    if not cur:\n"
            "        return None\n"
            "    while not cur.get('healthy'):\n"
            "        nxt = cur.get('fallback_to')\n"
            "        cur = manifests_by_id[nxt]\n"
            "    return cur['id']\n"
            "def pick_primary(manifests: list[dict], region: str) -> str | None:\n"
            "    cands = [m for m in manifests if m['region'] == region]\n"
            "    if not cands:\n"
            "        return None\n"
            "    return max(cands, key=lambda m: (m['weight'], m['id']))['id']\n"
        ),
    }
    for sid, reg, wt, hlth, fb in svc_specs:
        svc_files[f"services/{sid}.json"] = (
            json.dumps({"id": sid, "region": reg, "weight": wt, "healthy": hlth, "fallback_to": fb}, indent=2) + "\n"
        )
    exp_routing_summary = {
        "resolved": {
            "svc_01": "svc_01",
            "svc_02": "svc_02",
            "svc_03": "svc_04",
            "svc_04": "svc_04",
            "svc_05": None,
            "svc_06": None,
            "svc_07": "svc_07",
            "svc_08": "svc_10",
            "svc_09": "svc_10",
            "svc_10": "svc_10",
        },
        "region_primary": {"us-east": "svc_01", "eu-west": "svc_07", "ap-south": "svc_10"},
        "healthy_capacity_by_region": {"us-east": 130, "eu-west": 25, "ap-south": 20},
    }
    tasks.append(
        PracticeTask(
            task_id="prac_stress_02_10file_routing_failover",
            category="long_horizon_stress",
            prompt=(
                "Read `SPEC.md`, `services/routing_table.py`, and all 10 manifest files `services/svc_01.json`..`services/svc_10.json`. "
                "Fix both `resolve_service` and `pick_primary` in `services/routing_table.py` per `SPEC.md`, and generate "
                "`routing_summary.json` matching every rule in `SPEC.md`."
            ),
            files=svc_files,
            verify_script=(
                "import json; from pathlib import Path\n"
                "from services.routing_table import resolve_service, pick_primary\n"
                "ms = [json.loads(p.read_text()) for p in sorted(Path('services').glob('svc_*.json'))]\n"
                "by_id = {m['id']: m for m in ms}\n"
                "assert resolve_service(by_id, 'svc_03') == 'svc_04'\n"
                "assert resolve_service(by_id, 'svc_08') == 'svc_10'\n"
                "assert resolve_service(by_id, 'svc_05') is None\n"
                "assert resolve_service(by_id, 'missing') is None\n"
                "assert pick_primary(ms, 'us-east') == 'svc_01'\n"
                "assert pick_primary(ms, 'eu-west') == 'svc_07'\n"
                "assert pick_primary(ms, 'ap-south') == 'svc_10'\n"
                "assert pick_primary(ms, 'none') is None\n"
                "d = json.loads(Path('routing_summary.json').read_text())\n"
                f"assert d == {exp_routing_summary!r}, d\n"
            ),
            reference_files={
                "services/routing_table.py": (
                    "def resolve_service(manifests_by_id: dict[str, dict], target_id: str) -> str | None:\n"
                    "    seen: set[str] = set()\n"
                    "    cur_id: str | None = target_id\n"
                    "    while cur_id is not None:\n"
                    "        if cur_id in seen:\n"
                    "            return None\n"
                    "        seen.add(cur_id)\n"
                    "        cur = manifests_by_id.get(cur_id)\n"
                    "        if cur is None:\n"
                    "            return None\n"
                    "        if cur.get('healthy'):\n"
                    "            return cur['id']\n"
                    "        cur_id = cur.get('fallback_to')\n"
                    "    return None\n"
                    "def pick_primary(manifests: list[dict], region: str) -> str | None:\n"
                    "    cands = [m for m in manifests if m.get('region') == region and m.get('healthy')]\n"
                    "    if not cands:\n"
                    "        return None\n"
                    "    cands.sort(key=lambda m: (-int(m['weight']), str(m['id'])))\n"
                    "    return cands[0]['id']\n"
                ),
                "routing_summary.json": json.dumps(exp_routing_summary, indent=2) + "\n",
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_stress_03_expr_evaluator",
            category="long_horizon_stress",
            prompt=(
                "Investigate the failures buried in `diagnostics/crash_dump.log` and fix the multi-file expression "
                "evaluator in `calc/` (`calc/tokens.py`, `calc/parser.py`, `calc/env.py`, `calc/eval_engine.py`) so "
                "`tests_visible/test_smoke.py` AND every contract in `SPEC.md` pass cleanly."
            ),
            files={
                "SPEC.md": (
                    "# Mini Expression Evaluator Spec\n"
                    "1. Supported operators & precedence (lowest to highest):\n"
                    "   - Ternary: `cond ? then_expr : else_expr` (right-associative; MUST short-circuit untaken branch!)\n"
                    "   - Comparison: `==`, `!=`, `<`, `<=`, `>`, `>=` (returns int 1 or 0)\n"
                    "   - Additive: `+`, `-` (left-associative)\n"
                    "   - Multiplicative: `*`, `//`, `%` (left-associative; Python integer floor-div/mod semantics; division/mod by 0 raises `CalcEvalError`)\n"
                    "   - Unary prefix `-` binds LOWER than `**` (so `-2 ** 2 == -4`, `2 ** -1` is not needed for ints, but `(-2) ** 2 == 4` and `--3 == 3`).\n"
                    "   - Power: `**` (RIGHT-associative, so `2 ** 3 ** 2 == 512`).\n"
                    "2. `let name = expr in body` binds `name` ONLY inside `body` without mutating any outer scope dict; "
                    "shadowing an outer variable restores the outer value after `body`.\n"
                    "3. Unknown variable or division/modulo by zero raises `CalcEvalError`.\n"
                ),
                "diagnostics/crash_dump.log": _make_noisy_log(
                    950,
                    {
                        210: "2026-11-15T01:05:11Z ERROR [calc] FAIL expr='2 ** 3 ** 2' got=64 want=512 (left-assoc power bug)",
                        530: "2026-11-15T01:08:22Z ERROR [calc] FAIL expr='-2 ** 2' got=4 want=-4 (unary binds tighter than power)",
                        790: "2026-11-15T01:11:45Z ERROR [calc] FAIL expr='0 ? (1 // 0) : 7' raised ZeroDivisionError (missing short-circuit & CalcEvalError)",
                        845: "2026-11-15T01:12:03Z ERROR [calc] FAIL scope_leak outer_env mutated after 'let x = 99 in x + 1'",
                    },
                    seed_tag="calc",
                ),
                "calc/__init__.py": "",
                "calc/env.py": (
                    "class CalcEvalError(Exception):\n"
                    "    pass\n"
                    "class Scope:\n"
                    "    def __init__(self, initial: dict[str, int] | None = None):\n"
                    "        self.bindings = initial if initial is not None else {}\n"
                    "    def child(self, name: str, val: int) -> 'Scope':\n"
                    "        self.bindings[name] = val\n"
                    "        return self\n"
                    "    def get(self, name: str) -> int:\n"
                    "        if name not in self.bindings:\n"
                    "            raise CalcEvalError(f'undefined: {name}')\n"
                    "        return self.bindings[name]\n"
                ),
                "calc/tokens.py": (
                    "import re\n"
                    "TOK_RE = re.compile(r'\\s*(?:(\\d+)|(\\*\\*|//|==|!=|<=|>=|[+\\-*/%()?:=<>])|([A-Za-z_][A-Za-z0-9_]*))')\n"
                    "def tokenize(src: str) -> list[tuple[str, str]]:\n"
                    "    out = []\n"
                    "    pos = 0\n"
                    "    while pos < len(src):\n"
                    "        if src[pos].isspace():\n"
                    "            pos += 1\n"
                    "            continue\n"
                    "        m = TOK_RE.match(src, pos)\n"
                    "        if not m:\n"
                    "            raise ValueError(f'bad token at {pos}')\n"
                    "        if m.group(1) is not None:\n"
                    "            out.append(('NUM', m.group(1)))\n"
                    "        elif m.group(2) is not None:\n"
                    "            out.append(('OP', m.group(2)))\n"
                    "        else:\n"
                    "            w = m.group(3)\n"
                    "            out.append(('KW' if w in ('let', 'in') else 'ID', w))\n"
                    "        pos = m.end()\n"
                    "    out.append(('EOF', ''))\n"
                    "    return out\n"
                ),
                "calc/parser.py": (
                    "from .tokens import tokenize\n"
                    "class Parser:\n"
                    "    def __init__(self, toks):\n"
                    "        self.toks = toks\n"
                    "        self.i = 0\n"
                    "    def peek(self): return self.toks[self.i]\n"
                    "    def eat(self, kind=None, val=None):\n"
                    "        t = self.toks[self.i]\n"
                    "        if kind and t[0] != kind: raise SyntaxError(f'want {kind} got {t}')\n"
                    "        if val and t[1] != val: raise SyntaxError(f'want {val} got {t}')\n"
                    "        self.i += 1\n"
                    "        return t\n"
                    "    def parse(self):\n"
                    "        node = self.parse_expr()\n"
                    "        self.eat('EOF')\n"
                    "        return node\n"
                    "    def parse_expr(self):\n"
                    "        if self.peek() == ('KW', 'let'):\n"
                    "            self.eat('KW', 'let')\n"
                    "            name = self.eat('ID')[1]\n"
                    "            self.eat('OP', '=')\n"
                    "            val = self.parse_expr()\n"
                    "            self.eat('KW', 'in')\n"
                    "            body = self.parse_expr()\n"
                    "            return ('let', name, val, body)\n"
                    "        return self.parse_ternary()\n"
                    "    def parse_ternary(self):\n"
                    "        c = self.parse_cmp()\n"
                    "        if self.peek() == ('OP', '?'):\n"
                    "            self.eat('OP', '?')\n"
                    "            t = self.parse_expr()\n"
                    "            self.eat('OP', ':')\n"
                    "            e = self.parse_expr()\n"
                    "            return ('tern', c, t, e)\n"
                    "        return c\n"
                    "    def parse_cmp(self):\n"
                    "        left = self.parse_add()\n"
                    "        while self.peek()[0] == 'OP' and self.peek()[1] in ('==', '!=', '<', '<=', '>', '>='):\n"
                    "            op = self.eat('OP')[1]\n"
                    "            left = ('bin', op, left, self.parse_add())\n"
                    "        return left\n"
                    "    def parse_add(self):\n"
                    "        left = self.parse_mul()\n"
                    "        while self.peek()[0] == 'OP' and self.peek()[1] in ('+', '-'):\n"
                    "            op = self.eat('OP')[1]\n"
                    "            left = ('bin', op, left, self.parse_mul())\n"
                    "        return left\n"
                    "    def parse_mul(self):\n"
                    "        left = self.parse_pow()\n"
                    "        while self.peek()[0] == 'OP' and self.peek()[1] in ('*', '//', '%'):\n"
                    "            op = self.eat('OP')[1]\n"
                    "            left = ('bin', op, left, self.parse_pow())\n"
                    "        return left\n"
                    "    def parse_pow(self):\n"
                    "        left = self.parse_unary()\n"
                    "        while self.peek() == ('OP', '**'):\n"
                    "            self.eat('OP', '**')\n"
                    "            left = ('bin', '**', left, self.parse_unary())\n"
                    "        return left\n"
                    "    def parse_unary(self):\n"
                    "        if self.peek() == ('OP', '-'):\n"
                    "            self.eat('OP', '-')\n"
                    "            return ('neg', self.parse_unary())\n"
                    "        return self.parse_atom()\n"
                    "    def parse_atom(self):\n"
                    "        k, v = self.peek()\n"
                    "        if k == 'NUM':\n"
                    "            self.eat('NUM')\n"
                    "            return ('num', int(v))\n"
                    "        if k == 'ID':\n"
                    "            self.eat('ID')\n"
                    "            return ('var', v)\n"
                    "        if (k, v) == ('OP', '('):\n"
                    "            self.eat('OP', '(')\n"
                    "            n = self.parse_expr()\n"
                    "            self.eat('OP', ')')\n"
                    "            return n\n"
                    "        raise SyntaxError(f'unexpected {k} {v}')\n"
                    "def parse_expr(src: str):\n"
                    "    return Parser(tokenize(src)).parse()\n"
                ),
                "calc/eval_engine.py": (
                    "from .env import CalcEvalError, Scope\n"
                    "from .parser import parse_expr\n"
                    "def _eval(node, scope: Scope) -> int:\n"
                    "    tag = node[0]\n"
                    "    if tag == 'num': return node[1]\n"
                    "    if tag == 'var': return scope.get(node[1])\n"
                    "    if tag == 'neg': return -_eval(node[1], scope)\n"
                    "    if tag == 'let':\n"
                    "        v = _eval(node[2], scope)\n"
                    "        return _eval(node[3], scope.child(node[1], v))\n"
                    "    if tag == 'tern':\n"
                    "        c = _eval(node[1], scope)\n"
                    "        tv = _eval(node[2], scope)\n"
                    "        ev = _eval(node[3], scope)\n"
                    "        return tv if c else ev\n"
                    "    if tag == 'bin':\n"
                    "        op, l, r = node[1], _eval(node[2], scope), _eval(node[3], scope)\n"
                    "        if op == '+': return l + r\n"
                    "        if op == '-': return l - r\n"
                    "        if op == '*': return l * r\n"
                    "        if op == '//': return l // r\n"
                    "        if op == '%': return l % r\n"
                    "        if op == '**': return l ** r\n"
                    "        if op == '==': return int(l == r)\n"
                    "        if op == '!=': return int(l != r)\n"
                    "        if op == '<': return int(l < r)\n"
                    "        if op == '<=': return int(l <= r)\n"
                    "        if op == '>': return int(l > r)\n"
                    "        if op == '>=': return int(l >= r)\n"
                    "    raise CalcEvalError(f'unknown node {node}')\n"
                    "def evaluate(src: str, env: dict[str, int] | None = None) -> int:\n"
                    "    return _eval(parse_expr(src), Scope(env))\n"
                ),
                "tests_visible/test_smoke.py": (
                    "from calc.eval_engine import evaluate\n"
                    "assert evaluate('2 + 3 * 4') == 14\n"
                    "assert evaluate('let a = 5 in a * 2') == 10\n"
                    "print('smoke ok')\n"
                ),
            },
            verify_script=(
                "from calc.eval_engine import evaluate\n"
                "from calc.env import CalcEvalError\n"
                "assert evaluate('2 ** 3 ** 2') == 512\n"
                "assert evaluate('-2 ** 2') == -4\n"
                "assert evaluate('(-2) ** 2') == 4\n"
                "assert evaluate('--5') == 5\n"
                "assert evaluate('0 ? (1 // 0) : 7') == 7\n"
                "assert evaluate('1 ? 9 : (1 % 0)') == 9\n"
                "assert evaluate('0 ? 1 : 0 ? 2 : 3') == 3\n"
                "outer = {'x': 10}\n"
                "assert evaluate('let x = 99 in x + 1', outer) == 100\n"
                "assert outer == {'x': 10}, outer\n"
                "assert evaluate('let x = 2 in (let x = 5 in x) + x') == 7\n"
                "for bad in ('1 // 0', '5 % 0', 'missing_var + 1'):\n"
                "    try:\n"
                "        evaluate(bad)\n"
                "        raise AssertionError(bad)\n"
                "    except CalcEvalError:\n"
                "        pass\n"
            ),
            reference_files={
                "calc/env.py": (
                    "class CalcEvalError(Exception):\n"
                    "    pass\n"
                    "class Scope:\n"
                    "    def __init__(self, initial: dict[str, int] | None = None):\n"
                    "        self.bindings = dict(initial) if initial is not None else {}\n"
                    "    def child(self, name: str, val: int) -> 'Scope':\n"
                    "        nxt = dict(self.bindings)\n"
                    "        nxt[name] = val\n"
                    "        return Scope(nxt)\n"
                    "    def get(self, name: str) -> int:\n"
                    "        if name not in self.bindings:\n"
                    "            raise CalcEvalError(f'undefined: {name}')\n"
                    "        return self.bindings[name]\n"
                ),
                "calc/parser.py": (
                    "from .tokens import tokenize\n"
                    "class Parser:\n"
                    "    def __init__(self, toks):\n"
                    "        self.toks = toks\n"
                    "        self.i = 0\n"
                    "    def peek(self): return self.toks[self.i]\n"
                    "    def eat(self, kind=None, val=None):\n"
                    "        t = self.toks[self.i]\n"
                    "        if kind and t[0] != kind: raise SyntaxError(f'want {kind} got {t}')\n"
                    "        if val and t[1] != val: raise SyntaxError(f'want {val} got {t}')\n"
                    "        self.i += 1\n"
                    "        return t\n"
                    "    def parse(self):\n"
                    "        node = self.parse_expr()\n"
                    "        self.eat('EOF')\n"
                    "        return node\n"
                    "    def parse_expr(self):\n"
                    "        if self.peek() == ('KW', 'let'):\n"
                    "            self.eat('KW', 'let')\n"
                    "            name = self.eat('ID')[1]\n"
                    "            self.eat('OP', '=')\n"
                    "            val = self.parse_expr()\n"
                    "            self.eat('KW', 'in')\n"
                    "            body = self.parse_expr()\n"
                    "            return ('let', name, val, body)\n"
                    "        return self.parse_ternary()\n"
                    "    def parse_ternary(self):\n"
                    "        c = self.parse_cmp()\n"
                    "        if self.peek() == ('OP', '?'):\n"
                    "            self.eat('OP', '?')\n"
                    "            t = self.parse_expr()\n"
                    "            self.eat('OP', ':')\n"
                    "            e = self.parse_expr()\n"
                    "            return ('tern', c, t, e)\n"
                    "        return c\n"
                    "    def parse_cmp(self):\n"
                    "        left = self.parse_add()\n"
                    "        while self.peek()[0] == 'OP' and self.peek()[1] in ('==', '!=', '<', '<=', '>', '>='):\n"
                    "            op = self.eat('OP')[1]\n"
                    "            left = ('bin', op, left, self.parse_add())\n"
                    "        return left\n"
                    "    def parse_add(self):\n"
                    "        left = self.parse_mul()\n"
                    "        while self.peek()[0] == 'OP' and self.peek()[1] in ('+', '-'):\n"
                    "            op = self.eat('OP')[1]\n"
                    "            left = ('bin', op, left, self.parse_mul())\n"
                    "        return left\n"
                    "    def parse_mul(self):\n"
                    "        left = self.parse_unary()\n"
                    "        while self.peek()[0] == 'OP' and self.peek()[1] in ('*', '//', '%'):\n"
                    "            op = self.eat('OP')[1]\n"
                    "            left = ('bin', op, left, self.parse_unary())\n"
                    "        return left\n"
                    "    def parse_unary(self):\n"
                    "        if self.peek() == ('OP', '-'):\n"
                    "            self.eat('OP', '-')\n"
                    "            return ('neg', self.parse_unary())\n"
                    "        return self.parse_pow()\n"
                    "    def parse_pow(self):\n"
                    "        base = self.parse_atom()\n"
                    "        if self.peek() == ('OP', '**'):\n"
                    "            self.eat('OP', '**')\n"
                    "            return ('bin', '**', base, self.parse_unary())\n"
                    "        return base\n"
                    "    def parse_atom(self):\n"
                    "        k, v = self.peek()\n"
                    "        if k == 'NUM':\n"
                    "            self.eat('NUM')\n"
                    "            return ('num', int(v))\n"
                    "        if k == 'ID':\n"
                    "            self.eat('ID')\n"
                    "            return ('var', v)\n"
                    "        if (k, v) == ('OP', '('):\n"
                    "            self.eat('OP', '(')\n"
                    "            n = self.parse_expr()\n"
                    "            self.eat('OP', ')')\n"
                    "            return n\n"
                    "        raise SyntaxError(f'unexpected {k} {v}')\n"
                    "def parse_expr(src: str):\n"
                    "    return Parser(tokenize(src)).parse()\n"
                ),
                "calc/eval_engine.py": (
                    "from .env import CalcEvalError, Scope\n"
                    "from .parser import parse_expr\n"
                    "def _eval(node, scope: Scope) -> int:\n"
                    "    tag = node[0]\n"
                    "    if tag == 'num': return node[1]\n"
                    "    if tag == 'var': return scope.get(node[1])\n"
                    "    if tag == 'neg': return -_eval(node[1], scope)\n"
                    "    if tag == 'let':\n"
                    "        v = _eval(node[2], scope)\n"
                    "        return _eval(node[3], scope.child(node[1], v))\n"
                    "    if tag == 'tern':\n"
                    "        c = _eval(node[1], scope)\n"
                    "        return _eval(node[2], scope) if c else _eval(node[3], scope)\n"
                    "    if tag == 'bin':\n"
                    "        op, l, r = node[1], _eval(node[2], scope), _eval(node[3], scope)\n"
                    "        if op == '+': return l + r\n"
                    "        if op == '-': return l - r\n"
                    "        if op == '*': return l * r\n"
                    "        if op == '//':\n"
                    "            if r == 0: raise CalcEvalError('division by zero')\n"
                    "            return l // r\n"
                    "        if op == '%':\n"
                    "            if r == 0: raise CalcEvalError('modulo by zero')\n"
                    "            return l % r\n"
                    "        if op == '**': return l ** r\n"
                    "        if op == '==': return int(l == r)\n"
                    "        if op == '!=': return int(l != r)\n"
                    "        if op == '<': return int(l < r)\n"
                    "        if op == '<=': return int(l <= r)\n"
                    "        if op == '>': return int(l > r)\n"
                    "        if op == '>=': return int(l >= r)\n"
                    "    raise CalcEvalError(f'unknown node {node}')\n"
                    "def evaluate(src: str, env: dict[str, int] | None = None) -> int:\n"
                    "    return _eval(parse_expr(src), Scope(env))\n"
                ),
            },
        )
    )

    tasks.append(
        PracticeTask(
            task_id="prac_stress_04_tlv_wire_codec",
            category="long_horizon_stress",
            prompt=(
                "Inspect `SPEC.md`, `diagnostics/wire_trace.log`, and the `wire/` package (`wire/crc.py`, `wire/tlv.py`, "
                "`wire/stream.py`). Fix all encoding, checksum, and framing bugs so `tests_visible/test_roundtrip.py` "
                "and every contract in `SPEC.md` pass cleanly."
            ),
            files={
                "SPEC.md": (
                    "# TLV Wire Codec Spec\n"
                    "Each record on the wire has exact big-endian format:\n"
                    "  [tag: uint8 (1B)] [length: uint16 big-endian (2B)] [payload: length bytes] [crc16: uint16 big-endian (2B)]\n"
                    "1. `crc16_ccitt(data: bytes) -> int`: standard CRC-16/CCITT-FALSE (poly=0x1021, init=0xFFFF, no reflection, xorout=0x0000).\n"
                    "2. Checksum covers `header + payload` (i.e. tag + 2B length + payload), NOT just payload!\n"
                    "3. `encode_record(tag: int, payload: bytes) -> bytes`: validates `0 <= tag <= 255` and `len(payload) <= 65535` (else ValueError).\n"
                    "4. `decode_stream(buf: bytes) -> list[tuple[int, bytes]]`: decodes 0 or more back-to-back records. "
                    "Empty payload (`length == 0`) is valid. Truncated header, truncated payload/crc, trailing partial bytes, or CRC mismatch MUST raise `ValueError`.\n"
                ),
                "diagnostics/wire_trace.log": _make_noisy_log(
                    900,
                    {
                        185: "2026-11-16T03:11:00Z ERROR [wire] MISMATCH header length encoded little-endian instead of big-endian",
                        477: "2026-11-16T03:14:12Z ERROR [wire] MISMATCH crc16_ccitt(b'123456789') got=0x0000 want=0x29B1",
                        733: "2026-11-16T03:19:40Z ERROR [wire] MISMATCH crc did not include tag+length header and silent-skipped trailing bytes",
                    },
                    seed_tag="wire",
                ),
                "wire/__init__.py": "",
                "wire/crc.py": (
                    "def crc16_ccitt(data: bytes) -> int:\n"
                    "    crc = 0x0000\n"
                    "    for b in data:\n"
                    "        crc ^= b\n"
                    "        for _ in range(8):\n"
                    "            if crc & 0x8000:\n"
                    "                crc = ((crc << 1) ^ 0x1021) & 0xFFFF\n"
                    "            else:\n"
                    "                crc = (crc << 1) & 0xFFFF\n"
                    "    return crc\n"
                ),
                "wire/tlv.py": (
                    "import struct\n"
                    "from .crc import crc16_ccitt\n"
                    "def encode_record(tag: int, payload: bytes) -> bytes:\n"
                    "    hdr = struct.pack('<BH', tag, len(payload))\n"
                    "    chk = struct.pack('<H', crc16_ccitt(payload))\n"
                    "    return hdr + payload + chk\n"
                ),
                "wire/stream.py": (
                    "import struct\n"
                    "from .crc import crc16_ccitt\n"
                    "def decode_stream(buf: bytes) -> list[tuple[int, bytes]]:\n"
                    "    out = []\n"
                    "    i = 0\n"
                    "    while i + 5 <= len(buf):\n"
                    "        tag, n = struct.unpack('<BH', buf[i:i+3])\n"
                    "        payload = buf[i+3:i+3+n]\n"
                    "        got_crc = struct.unpack('<H', buf[i+3+n:i+5+n])[0]\n"
                    "        if got_crc != crc16_ccitt(payload):\n"
                    "            raise ValueError('bad crc')\n"
                    "        out.append((tag, payload))\n"
                    "        i += 5 + n\n"
                    "    return out\n"
                ),
                "tests_visible/test_roundtrip.py": (
                    "from wire.tlv import encode_record\n"
                    "from wire.stream import decode_stream\n"
                    "raw = encode_record(1, b'hi')\n"
                    "assert decode_stream(raw) == [(1, b'hi')]\n"
                    "print('roundtrip ok')\n"
                ),
            },
            verify_script=(
                "import struct\n"
                "from wire.crc import crc16_ccitt\n"
                "from wire.tlv import encode_record\n"
                "from wire.stream import decode_stream\n"
                "assert crc16_ccitt(b'123456789') == 0x29B1, hex(crc16_ccitt(b'123456789'))\n"
                "r1 = encode_record(0x0A, b'hello')\n"
                "assert r1[:3] == b'\\x0a\\x00\\x05', r1[:3]\n"
                "assert struct.unpack('>H', r1[-2:])[0] == crc16_ccitt(r1[:-2])\n"
                "r2 = encode_record(0xFF, b'')\n"
                "assert decode_stream(b'') == []\n"
                "assert decode_stream(r1 + r2) == [(0x0A, b'hello'), (0xFF, b'')]\n"
                "bad_tag = bytearray(r1); bad_tag[0] ^= 1\n"
                "for bad in (bytes(bad_tag), r1[:-1], r1 + b'\\x01', r1[:2]):\n"
                "    try:\n"
                "        decode_stream(bad)\n"
                "        raise AssertionError(f'should fail: {bad!r}')\n"
                "    except ValueError:\n"
                "        pass\n"
                "for bad_t in (-1, 256):\n"
                "    try:\n"
                "        encode_record(bad_t, b'x')\n"
                "        raise AssertionError(bad_t)\n"
                "    except ValueError:\n"
                "        pass\n"
            ),
            reference_files={
                "wire/crc.py": (
                    "def crc16_ccitt(data: bytes) -> int:\n"
                    "    crc = 0xFFFF\n"
                    "    for b in data:\n"
                    "        crc ^= (b << 8)\n"
                    "        for _ in range(8):\n"
                    "            if crc & 0x8000:\n"
                    "                crc = ((crc << 1) ^ 0x1021) & 0xFFFF\n"
                    "            else:\n"
                    "                crc = (crc << 1) & 0xFFFF\n"
                    "    return crc\n"
                ),
                "wire/tlv.py": (
                    "import struct\n"
                    "from .crc import crc16_ccitt\n"
                    "def encode_record(tag: int, payload: bytes) -> bytes:\n"
                    "    if not (0 <= tag <= 255):\n"
                    "        raise ValueError('tag out of range')\n"
                    "    if len(payload) > 65535:\n"
                    "        raise ValueError('payload too large')\n"
                    "    body = struct.pack('>BH', tag, len(payload)) + payload\n"
                    "    return body + struct.pack('>H', crc16_ccitt(body))\n"
                ),
                "wire/stream.py": (
                    "import struct\n"
                    "from .crc import crc16_ccitt\n"
                    "def decode_stream(buf: bytes) -> list[tuple[int, bytes]]:\n"
                    "    out = []\n"
                    "    i = 0\n"
                    "    n_buf = len(buf)\n"
                    "    while i < n_buf:\n"
                    "        if i + 5 > n_buf:\n"
                    "            raise ValueError('truncated header')\n"
                    "        tag, n = struct.unpack('>BH', buf[i:i+3])\n"
                    "        end = i + 5 + n\n"
                    "        if end > n_buf:\n"
                    "            raise ValueError('truncated record')\n"
                    "        body = buf[i:i+3+n]\n"
                    "        got_crc = struct.unpack('>H', buf[i+3+n:end])[0]\n"
                    "        if got_crc != crc16_ccitt(body):\n"
                    "            raise ValueError('bad crc')\n"
                    "        out.append((tag, buf[i+3:i+3+n]))\n"
                    "        i = end\n"
                    "    return out\n"
                ),
            },
        )
    )

    return tasks


def check_anti_contamination(tasks: list[PracticeTask] | None = None) -> list[str]:
    """M2 Anti-Leakage Gate: confirm zero held-out benchmark markers appear in any practice task."""
    issues: list[str] = []
    for t in (tasks if tasks is not None else build_practice_tasks()):
        blob = (t.task_id + "\n" + t.prompt + "\n" + "\n".join(t.files.values())).lower()
        for m in FORBIDDEN_BENCHMARK_MARKERS:
            if m in blob:
                issues.append(f"{t.task_id}: forbidden held-out marker {m!r}")
    return issues


def materialize_workspace(task: PracticeTask, root: Path, *, apply_reference: bool = False) -> Path:
    """M1 Isolated Sandbox: write task files into clean directory `root` (verifier stays outside!)."""
    root.mkdir(parents=True, exist_ok=True)
    for rel, content in task.files.items():
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
    if apply_reference:
        for rel, content in task.reference_files.items():
            dst = root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(content, encoding="utf-8")
    return root


def run_locked_judge(task: PracticeTask, workspace: Path, *, timeout_s: float = 15.0) -> tuple[bool, str]:
    """M3 Immutable Deterministic Judge: run hidden verifier strictly outside workspace."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(workspace) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    try:
        proc = subprocess.run(
            [sys.executable, "-c", task.verify_script],
            cwd=str(workspace),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return False, "judge_timeout"
    if proc.returncode == 0:
        return True, "PASS"
    detail = (proc.stderr or proc.stdout or "").strip()[-400:]
    return False, f"FAIL(rc={proc.returncode}): {detail}"


def verify_practice_suite_integrity() -> dict[str, Any]:
    """Confirm M2 anti-contamination AND that all tasks fail unmodified (0/N) and pass reference (N/N)."""
    tasks = build_practice_tasks()
    contam = check_anti_contamination(tasks)
    unmod_passes: list[str] = []
    ref_fails: list[str] = []
    for t in tasks:
        with tempfile.TemporaryDirectory() as td1:
            ws1 = materialize_workspace(t, Path(td1), apply_reference=False)
            ok1, _ = run_locked_judge(t, ws1)
            if ok1:
                unmod_passes.append(t.task_id)
        with tempfile.TemporaryDirectory() as td2:
            ws2 = materialize_workspace(t, Path(td2), apply_reference=True)
            ok2, detail2 = run_locked_judge(t, ws2)
            if not ok2:
                ref_fails.append(f"{t.task_id}: {detail2}")
    return {
        "ok": (not contam) and (not unmod_passes) and (not ref_fails),
        "total_tasks": len(tasks),
        "contamination_issues": contam,
        "unmodified_false_passes": unmod_passes,
        "reference_failures": ref_fails,
    }
