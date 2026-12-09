"""Lightweight offline/scheduled memory maintenance for Hermes-Mem0.

Three-stage pipeline:
1. Exact normalized deduplication (zero LLM cost).
2. Cosine-similarity vector clustering + LLM merge/delete suggestions (OSS Qdrant).
3. Dry-run Markdown preview and safe execution with pre-mutation rollback snapshot.

Can be invoked programmatically via ``run_maintain(...)`` or as a standalone CLI via
``python /path/to/_maintain.py --dry-run``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import re
import sys
import types
import unicodedata
from contextlib import closing, suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

logger = logging.getLogger(__name__)

_TRAILING_PUNCT = ".,!?;:。！？；："
_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_DEFAULT_USER_ID = "hermes-user"


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class MemoryRecord:
    """Single memory entry loaded for maintenance."""

    id: str
    memory: str
    created_at: str | None = None
    updated_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    vector: list[float] | None = None


@dataclass
class MaintainAction:
    """A single planned maintenance decision."""

    action: str  # "keep" | "delete" | "merge"
    stage: str = "exact_dedup"  # "exact_dedup" | "semantic_cluster"
    id: str | None = None
    keep_id: str | None = None
    delete_ids: list[str] = field(default_factory=list)
    merged_text: str | None = None
    reason: str = ""
    original_texts: dict[str, str] = field(default_factory=dict)


@dataclass
class MaintainPlan:
    """Complete maintenance plan produced before any mutation."""

    total_records: int
    exact_duplicate_groups: int = 0
    clusters_evaluated: int = 0
    clusters_skipped: int = 0
    actions: list[MaintainAction] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    records_by_id: dict[str, MemoryRecord] = field(default_factory=dict)

    @property
    def mutating_actions(self) -> list[MaintainAction]:
        return [a for a in self.actions if a.action in ("delete", "merge")]

    @property
    def delete_count(self) -> int:
        count = 0
        for a in self.actions:
            if a.action == "delete" and a.id:
                count += 1
            elif a.action == "merge":
                count += len(a.delete_ids)
        return count

    @property
    def merge_count(self) -> int:
        return sum(1 for a in self.actions if a.action == "merge")

    @property
    def affected_ids(self) -> list[str]:
        seen: set[str] = set()
        ordered: list[str] = []
        for a in self.mutating_actions:
            for candidate in (a.id, a.keep_id, *a.delete_ids):
                if candidate and candidate not in seen:
                    seen.add(candidate)
                    ordered.append(candidate)
        return ordered


@dataclass
class MaintainResult:
    """Outcome of a maintenance run (dry-run or applied)."""

    plan: MaintainPlan
    applied: bool = False
    backup_path: str | None = None
    deleted_ids: list[str] = field(default_factory=list)
    updated_ids: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    report_markdown: str = ""


# ---------------------------------------------------------------------------
# Stage 1: Exact normalized deduplication (zero LLM cost)
# ---------------------------------------------------------------------------


def normalize_memory_text(text: str) -> str:
    """Normalize memory text for exact duplicate detection.

    Applies Unicode NFC normalization, lowercasing, whitespace collapsing,
    and stripping of trailing ASCII/CJK punctuation.
    """
    normalized = unicodedata.normalize("NFC", text or "").strip().lower()
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.rstrip(_TRAILING_PUNCT + " ")


def _parse_iso_timestamp(value: Any) -> float | None:
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _record_recency_key(record: MemoryRecord, index: int) -> tuple[int, float, int]:
    """Sort key picking newest record (updated_at -> created_at -> last seen)."""
    ts = _parse_iso_timestamp(record.updated_at)
    if ts is None:
        ts = _parse_iso_timestamp(record.created_at)
    if ts is not None:
        return (1, ts, index)
    return (0, 0.0, index)


def find_exact_duplicates(
    records: Sequence[MemoryRecord],
) -> tuple[list[MemoryRecord], list[MaintainAction], int]:
    """Group exact normalized duplicates, keeping the newest record per group.

    Returns ``(surviving_records, delete_actions, duplicate_group_count)``.
    """
    groups: dict[str, list[tuple[int, MemoryRecord]]] = {}
    for idx, rec in enumerate(records):
        key = normalize_memory_text(rec.memory)
        if not key:
            continue
        groups.setdefault(key, []).append((idx, rec))

    deleted_ids: set[str] = set()
    actions: list[MaintainAction] = []
    dup_groups = 0

    for entries in groups.values():
        if len(entries) < 2:
            continue
        dup_groups += 1
        winner_idx, winner = max(entries, key=lambda pair: _record_recency_key(pair[1], pair[0]))
        for idx, rec in entries:
            if idx == winner_idx:
                continue
            deleted_ids.add(rec.id)
            actions.append(
                MaintainAction(
                    action="delete",
                    stage="exact_dedup",
                    id=rec.id,
                    keep_id=winner.id,
                    reason="exact_duplicate",
                    original_texts={rec.id: rec.memory, winner.id: winner.memory},
                )
            )

    surviving = [r for r in records if r.id not in deleted_ids]
    return surviving, actions, dup_groups


# ---------------------------------------------------------------------------
# Stage 2: Vector clustering & LLM merge/conflict suggestions
# ---------------------------------------------------------------------------


def _extract_valid_unit_vector(vector: Any) -> list[float] | None:
    """Return a unit-length float list if ``vector`` is a valid non-zero dense vector."""
    if not isinstance(vector, (list, tuple)) or not vector:
        return None
    floats: list[float] = []
    sq_sum = 0.0
    for val in vector:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        fval = float(val)
        if not math.isfinite(fval):
            return None
        floats.append(fval)
        sq_sum += fval * fval
    if sq_sum <= 0.0:
        return None
    inv_norm = 1.0 / math.sqrt(sq_sum)
    return [v * inv_norm for v in floats]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def cluster_records(
    records: Sequence[MemoryRecord],
    threshold: float = 0.88,
    max_cluster_size: int = 10,
) -> list[list[MemoryRecord]]:
    """Cluster records with pairwise cosine similarity >= ``threshold``.

    Only records with valid non-empty numeric dense vectors are considered.
    Connected components are formed greedily and bounded to ``max_cluster_size``.
    Returns clusters with size >= 2.
    """
    if max_cluster_size < 2:
        return []

    eligible: list[tuple[MemoryRecord, list[float]]] = []
    for rec in records:
        unit = _extract_valid_unit_vector(rec.vector)
        if unit is not None:
            eligible.append((rec, unit))

    n = len(eligible)
    if n < 2:
        return []

    # Build adjacency lists with similarity scores for pairs >= threshold.
    neighbors: list[list[tuple[float, int]]] = [[] for _ in range(n)]
    for i in range(n):
        vec_i = eligible[i][1]
        dim_i = len(vec_i)
        for j in range(i + 1, n):
            vec_j = eligible[j][1]
            if len(vec_j) != dim_i:
                continue
            sim = _dot(vec_i, vec_j)
            if sim >= threshold:
                neighbors[i].append((sim, j))
                neighbors[j].append((sim, i))

    for adj in neighbors:
        adj.sort(key=lambda pair: (-pair[0], pair[1]))

    visited = [False] * n
    clusters: list[list[MemoryRecord]] = []

    for start in range(n):
        if visited[start] or not neighbors[start]:
            continue
        # Greedy BFS bounded to max_cluster_size, preferring highest similarity edges.
        visited[start] = True
        component_indices = [start]
        queue_idx = 0
        while queue_idx < len(component_indices) and len(component_indices) < max_cluster_size:
            curr = component_indices[queue_idx]
            queue_idx += 1
            for _sim, nxt in neighbors[curr]:
                if not visited[nxt]:
                    visited[nxt] = True
                    component_indices.append(nxt)
                    if len(component_indices) >= max_cluster_size:
                        break
        if len(component_indices) >= 2:
            clusters.append([eligible[idx][0] for idx in component_indices])

    return clusters


def build_cluster_prompt(cluster: Sequence[MemoryRecord]) -> str:
    """Build a strict-JSON prompt asking an LLM to review a cluster of similar memories."""
    items = [
        {
            "id": r.id,
            "memory": r.memory,
            "updated_at": r.updated_at or r.created_at or "",
        }
        for r in cluster
    ]
    return (
        "You are auditing a cluster of highly similar user memories for duplicates, "
        "redundancy, or contradictions.\n"
        "Decide whether each memory should be kept, deleted, or merged.\n"
        "Rules:\n"
        "- Only use memory IDs that appear in the input list below.\n"
        "- If memories are distinct and complementary, keep them.\n"
        "- If one memory supersedes or contradicts an older one, delete the outdated one or merge them favoring the newer fact.\n"
        "- Return ONLY valid JSON as an array of action objects matching these exact schemas:\n"
        '  {"action": "keep", "id": "<memory_id>"}\n'
        '  {"action": "delete", "id": "<memory_id>", "reason": "<brief reason>"}\n'
        '  {"action": "merge", "keep_id": "<memory_id>", "delete_ids": ["<memory_id>", ...], "merged_text": "<consolidated fact>", "reason": "<brief reason>"}\n\n'
        f"Memories:\n{json.dumps(items, ensure_ascii=False, indent=2)}\n"
    )


def _strip_json_fences(raw: str) -> str:
    text = (raw or "").strip()
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text


def parse_cluster_actions(
    raw_response: str,
    cluster: Sequence[MemoryRecord],
) -> list[MaintainAction]:
    """Parse and validate LLM JSON output against the cluster's real memory IDs.

    Raises ``ValueError`` if the response is not valid JSON or has an invalid
    top-level shape. Individual actions referencing hallucinated IDs (not in
    ``cluster``) are rejected with a warning so unrelated memories can never be
    modified or deleted.
    """
    cleaned = _strip_json_fences(raw_response)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON from LLM: {exc}") from exc

    if isinstance(parsed, dict) and isinstance(parsed.get("actions"), list):
        raw_actions = parsed["actions"]
    elif isinstance(parsed, list):
        raw_actions = parsed
    else:
        raise ValueError("LLM response JSON must be a list of actions or {'actions': [...]}")

    records_by_id = {r.id: r for r in cluster}
    valid_ids = set(records_by_id)
    actions: list[MaintainAction] = []
    claimed_deleted: set[str] = set()
    claimed_kept: set[str] = set()

    for item in raw_actions:
        if not isinstance(item, dict):
            logger.warning("Skipping non-dict action from LLM: %r", item)
            continue
        kind = str(item.get("action") or "").strip().lower()
        reason = str(item.get("reason") or "").strip()

        if kind == "keep":
            mem_id = item.get("id")
            if not isinstance(mem_id, str) or mem_id not in valid_ids:
                logger.warning("Rejecting keep action with unknown memory ID: %r", mem_id)
                continue
            actions.append(
                MaintainAction(
                    action="keep",
                    stage="semantic_cluster",
                    id=mem_id,
                    reason=reason,
                    original_texts={mem_id: records_by_id[mem_id].memory},
                )
            )
            claimed_kept.add(mem_id)

        elif kind == "delete":
            mem_id = item.get("id")
            if not isinstance(mem_id, str) or mem_id not in valid_ids:
                logger.warning("Rejecting delete action with unknown memory ID: %r", mem_id)
                continue
            if mem_id in claimed_deleted or mem_id in claimed_kept:
                logger.warning("Skipping conflicting/duplicate delete for ID: %r", mem_id)
                continue
            claimed_deleted.add(mem_id)
            actions.append(
                MaintainAction(
                    action="delete",
                    stage="semantic_cluster",
                    id=mem_id,
                    reason=reason or "semantic_duplicate",
                    original_texts={mem_id: records_by_id[mem_id].memory},
                )
            )

        elif kind == "merge":
            keep_id = item.get("keep_id")
            delete_ids_raw = item.get("delete_ids")
            merged_text = item.get("merged_text")
            if not isinstance(keep_id, str) or keep_id not in valid_ids:
                logger.warning("Rejecting merge action with unknown keep_id: %r", keep_id)
                continue
            if not isinstance(delete_ids_raw, list) or not delete_ids_raw:
                logger.warning("Rejecting merge action with empty/invalid delete_ids: %r", delete_ids_raw)
                continue
            if not isinstance(merged_text, str) or not merged_text.strip():
                logger.warning("Rejecting merge action with empty merged_text for keep_id=%r", keep_id)
                continue

            # Reject the entire merge if ANY delete_id is hallucinated or equals keep_id.
            invalid_del = [
                did for did in delete_ids_raw
                if not isinstance(did, str) or did not in valid_ids or did == keep_id
            ]
            if invalid_del:
                logger.warning(
                    "Rejecting merge action for keep_id=%r due to invalid/hallucinated delete_ids=%r",
                    keep_id,
                    invalid_del,
                )
                continue

            deduped_delete_ids = list(dict.fromkeys(delete_ids_raw))
            if keep_id in claimed_deleted or any(d in claimed_deleted or d in claimed_kept for d in deduped_delete_ids):
                logger.warning("Skipping conflicting merge for keep_id=%r", keep_id)
                continue

            claimed_kept.add(keep_id)
            claimed_deleted.update(deduped_delete_ids)
            orig_texts = {keep_id: records_by_id[keep_id].memory}
            for did in deduped_delete_ids:
                orig_texts[did] = records_by_id[did].memory

            actions.append(
                MaintainAction(
                    action="merge",
                    stage="semantic_cluster",
                    keep_id=keep_id,
                    delete_ids=deduped_delete_ids,
                    merged_text=merged_text.strip(),
                    reason=reason or "semantic_merge",
                    original_texts=orig_texts,
                )
            )
        else:
            logger.warning("Skipping unrecognized action type from LLM: %r", kind)

    return actions


# ---------------------------------------------------------------------------
# Stage 3: Reporting, backup snapshot & safe execution
# ---------------------------------------------------------------------------


def is_local_qdrant_config(config: dict[str, Any] | None) -> bool:
    """Return True if config points at local file-mode Qdrant (path set, no remote url/host)."""
    if not isinstance(config, dict):
        return False
    if config.get("mode", "platform") != "oss":
        return False
    vs = config.get("oss", {}).get("vector_store", {})
    if not isinstance(vs, dict):
        return False
    if str(vs.get("provider") or "qdrant").strip().lower() != "qdrant":
        return False
    vs_cfg = vs.get("config", {})
    if not isinstance(vs_cfg, dict):
        return False
    remote = bool(vs_cfg.get("url") or vs_cfg.get("host"))
    return bool(vs_cfg.get("path")) and not remote


def _escape_md_cell(text: str) -> str:
    return (text or "").replace("\n", " ").replace("|", "\\|").strip()


def format_plan_markdown(plan: MaintainPlan) -> str:
    """Render a MaintainPlan into a clean, human-readable Markdown report."""
    lines: list[str] = [
        "# Mem0 Memory Maintenance Plan",
        "",
        "## Summary",
        "",
        f"- **Total memories scanned**: {plan.total_records}",
        f"- **Exact duplicate groups**: {plan.exact_duplicate_groups}",
        f"- **Semantic clusters evaluated**: {plan.clusters_evaluated}",
        f"- **Semantic clusters skipped**: {plan.clusters_skipped}",
        f"- **Planned deletes**: {plan.delete_count}",
        f"- **Planned merges**: {plan.merge_count}",
    ]

    if plan.warnings:
        lines.extend(["", "## Warnings", ""])
        for warning in plan.warnings:
            lines.append(f"- {warning}")

    exact_actions = [a for a in plan.actions if a.stage == "exact_dedup" and a.action == "delete"]
    if exact_actions:
        lines.extend([
            "",
            "## Stage 1: Exact Normalized Duplicates",
            "",
            "| Delete ID | Keep ID | Memory | Reason |",
            "| :--- | :--- | :--- | :--- |",
        ])
        for act in exact_actions:
            orig = act.original_texts.get(act.id or "", "")
            lines.append(
                f"| `{act.id}` | `{act.keep_id}` | {_escape_md_cell(orig)} | `{act.reason}` |"
            )

    semantic_mutating = [
        a for a in plan.actions if a.stage == "semantic_cluster" and a.action in ("delete", "merge")
    ]
    if semantic_mutating:
        lines.extend(["", "## Stage 2: Semantic Merge & Delete Suggestions", ""])
        for idx, act in enumerate(semantic_mutating, start=1):
            if act.action == "merge":
                del_list = ", ".join(f"`{d}`" for d in act.delete_ids)
                lines.append(f"### {idx}. Merge -> keep `{act.keep_id}`, delete {del_list}")
                lines.append("")
                lines.append(f"- **Reason**: {act.reason}")
                lines.append(f"- **Merged text**: {act.merged_text}")
                lines.append("- **Original memories**:")
                for oid, otext in act.original_texts.items():
                    lines.append(f"  - `{oid}`: {otext}")
                lines.append("")
            elif act.action == "delete":
                orig = act.original_texts.get(act.id or "", "")
                lines.append(f"### {idx}. Delete `{act.id}`")
                lines.append("")
                lines.append(f"- **Reason**: {act.reason}")
                lines.append(f"- **Original text**: {orig}")
                lines.append("")

    if not plan.mutating_actions:
        lines.extend(["", "No changes recommended."])

    return "\n".join(lines).rstrip() + "\n"


def _resolve_hermes_home(hermes_home: Path | str | None = None) -> Path:
    if hermes_home is not None:
        return Path(hermes_home)
    try:
        from hermes_constants import get_hermes_home
        return Path(get_hermes_home())
    except Exception:
        return Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))


def write_backup_snapshot(
    plan: MaintainPlan,
    hermes_home: Path | str | None = None,
    *,
    timestamp: str | None = None,
) -> Path:
    """Write a rollback JSON snapshot of all affected original records (mode 0o600)."""
    home = _resolve_hermes_home(hermes_home)
    backups_dir = home / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)
    ts = timestamp or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    backup_path = backups_dir / f"mem0-maintain-{ts}.json"

    affected_records: list[dict[str, Any]] = []
    for mem_id in plan.affected_ids:
        rec = plan.records_by_id.get(mem_id)
        if rec is not None:
            affected_records.append({
                "id": rec.id,
                "memory": rec.memory,
                "created_at": rec.created_at,
                "updated_at": rec.updated_at,
                "metadata": rec.metadata,
            })
        else:
            # Fallback to original_texts captured on actions if record map omitted it.
            text = ""
            for act in plan.mutating_actions:
                if mem_id in act.original_texts:
                    text = act.original_texts[mem_id]
                    break
            affected_records.append({"id": mem_id, "memory": text})

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_affected": len(affected_records),
        "records": affected_records,
        "planned_actions": [
            {
                "action": a.action,
                "stage": a.stage,
                "id": a.id,
                "keep_id": a.keep_id,
                "delete_ids": list(a.delete_ids),
                "merged_text": a.merged_text,
                "reason": a.reason,
            }
            for a in plan.mutating_actions
        ],
    }

    tmp_path = backup_path.with_suffix(".json.tmp")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, backup_path)
        os.chmod(backup_path, 0o600)
    except Exception:
        with suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise

    return backup_path


def apply_maintain_plan(
    plan: MaintainPlan,
    *,
    update_fn: Callable[[str, str], Any],
    delete_fn: Callable[[str], Any],
    hermes_home: Path | str | None = None,
) -> MaintainResult:
    """Execute a MaintainPlan safely: write rollback snapshot first, then apply mutations."""
    report = format_plan_markdown(plan)
    if not plan.mutating_actions:
        return MaintainResult(plan=plan, applied=False, report_markdown=report)

    backup_path = write_backup_snapshot(plan, hermes_home=hermes_home)
    result = MaintainResult(
        plan=plan,
        applied=True,
        backup_path=str(backup_path),
        report_markdown=report,
    )

    for act in plan.mutating_actions:
        if act.action == "merge" and act.keep_id and act.merged_text:
            try:
                update_fn(act.keep_id, act.merged_text)
                result.updated_ids.append(act.keep_id)
            except Exception as exc:
                msg = f"merge update failed for {act.keep_id}: {exc}"
                logger.error(msg)
                result.errors.append(msg)
                # Do not delete source records if the merged update failed.
                continue
            for del_id in act.delete_ids:
                try:
                    delete_fn(del_id)
                    result.deleted_ids.append(del_id)
                except Exception as exc:
                    msg = f"merge delete failed for {del_id}: {exc}"
                    logger.error(msg)
                    result.errors.append(msg)
        elif act.action == "delete" and act.id:
            try:
                delete_fn(act.id)
                result.deleted_ids.append(act.id)
            except Exception as exc:
                msg = f"delete failed for {act.id}: {exc}"
                logger.error(msg)
                result.errors.append(msg)

    return result


# ---------------------------------------------------------------------------
# Config, default LLM, and backend helpers
# ---------------------------------------------------------------------------


def _read_secret(key: str, default: str = "") -> str:
    try:
        from agent.secret_scope import get_secret
        return get_secret(key, default)
    except Exception:
        return os.environ.get(key, default)


def _read_json_file(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("Failed to read JSON config %s: %s", path, exc)
        return {}


def load_maintain_config(hermes_home: Path | str | None = None) -> dict[str, Any]:
    """Load effective Mem0 config (env < mem0.json < hermes-mem0.json)."""
    home = _resolve_hermes_home(hermes_home)
    config: dict[str, Any] = {
        "mode": _read_secret("MEM0_MODE", "") or "platform",
        "host": _read_secret("MEM0_HOST", "") or "",
        "agent_id": _read_secret("MEM0_AGENT_ID", "") or "hermes",
        "oss": {},
    }
    if uid := _read_secret("MEM0_USER_ID", ""):
        config["user_id"] = uid
    merged = {
        **_read_json_file(home / "mem0.json"),
        **_read_json_file(home / "hermes-mem0.json"),
    }
    config.update({k: v for k, v in merged.items() if v is not None and v != ""})
    if config.get("mode", "platform") == "oss":
        config.setdefault("api_key", "")
    elif not config.get("api_key"):
        config["api_key"] = _read_secret("MEM0_API_KEY", "")
    return config


def _build_default_llm_fn(config: dict[str, Any]) -> Callable[[str], str] | None:
    """Build an OpenAI-compatible chat completion callable from ``oss.llm`` config."""
    llm_block = config.get("oss", {}).get("llm", {})
    if not isinstance(llm_block, dict):
        return None
    llm_cfg = llm_block.get("config", {})
    if not isinstance(llm_cfg, dict):
        return None

    model = str(llm_cfg.get("model") or "").strip()
    if not model:
        return None

    api_key = str(llm_cfg.get("api_key") or _read_secret("OPENAI_API_KEY", "")).strip()
    base_url = str(
        llm_cfg.get("openai_base_url")
        or llm_cfg.get("api_base")
        or llm_cfg.get("base_url")
        or llm_cfg.get("ollama_base_url")
        or _read_secret("OPENAI_API_BASE", "")
        or _read_secret("OPENAI_BASE_URL", "")
        or "https://api.openai.com/v1"
    ).strip()

    if not api_key and str(llm_block.get("provider") or "").strip().lower() == "ollama":
        api_key = "ollama"
        if not base_url.rstrip("/").endswith("/v1"):
            base_url = base_url.rstrip("/") + "/v1"

    if not api_key:
        logger.warning("No API key available for Stage 2 maintenance LLM; skipping LLM clustering.")
        return None

    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=base_url, timeout=60.0)

    def _call(prompt: str) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "system",
                    "content": "You are a precise memory deduplication assistant. Always output valid JSON only.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        return (resp.choices[0].message.content or "").strip()

    return _call


_STANDALONE_PKG = "_hermes_mem0_standalone"


def _load_backend_module():
    """Load sibling ``_backend.py`` in both package and standalone-script modes.

    When executed directly as ``python /path/to/_maintain.py``, ``__package__``
    is empty and adding ``~/.hermes/plugins`` to ``sys.path`` would shadow the
    installed ``mem0ai`` package (whose top-level module is ``mem0``). Instead,
    register a private synthetic package pointing at this plugin directory so
    relative imports inside ``_backend.py`` resolve without polluting ``sys.path``.
    """
    if __package__:
        from . import _backend
        return _backend

    backend_mod_name = f"{_STANDALONE_PKG}._backend"
    existing = sys.modules.get(backend_mod_name)
    if existing is not None:
        return existing

    pkg_dir = Path(__file__).resolve().parent
    pkg = sys.modules.get(_STANDALONE_PKG)
    if pkg is None:
        pkg = types.ModuleType(_STANDALONE_PKG)
        pkg.__path__ = [str(pkg_dir)]  # type: ignore[attr-defined]
        pkg.__package__ = _STANDALONE_PKG
        sys.modules[_STANDALONE_PKG] = pkg

    backend_path = pkg_dir / "_backend.py"
    spec = importlib.util.spec_from_file_location(backend_mod_name, backend_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load backend module from {backend_path}")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = _STANDALONE_PKG
    sys.modules[backend_mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(backend_mod_name, None)
        raise
    return module


def _create_default_backend(config: dict[str, Any]):
    backend_mod = _load_backend_module()
    mode = config.get("mode", "platform")
    if mode == "oss":
        return backend_mod.OSSBackend(config.get("oss", {}))
    host = config.get("host", "")
    api_key = config.get("api_key", "")
    if host:
        return backend_mod.SelfHostedBackend(api_key, host)
    return backend_mod.PlatformBackend(api_key)


def _extract_qdrant_dense_vector(raw_vec: Any) -> list[float] | None:
    if isinstance(raw_vec, list):
        return raw_vec
    if isinstance(raw_vec, dict):
        for val in raw_vec.values():
            if isinstance(val, list) and val and isinstance(val[0], (int, float)):
                return val
    return None


def _fetch_records_from_qdrant(
    vs_config: dict[str, Any],
    *,
    user_id: str | None = None,
    collection: str | None = None,
) -> list[MemoryRecord]:
    """Fetch memories with payloads and dense vectors directly from Qdrant."""
    from qdrant_client import QdrantClient, models

    collection_name = collection or vs_config.get("collection_name") or "mem0"
    path = vs_config.get("path")
    url = vs_config.get("url")
    host = vs_config.get("host")

    if url:
        client = QdrantClient(url=url, api_key=vs_config.get("api_key"))
    elif host:
        client = QdrantClient(
            host=host,
            port=vs_config.get("port") or 6333,
            api_key=vs_config.get("api_key"),
        )
    elif path:
        client = QdrantClient(path=os.path.expanduser(str(path)))
    else:
        raise ValueError("Qdrant vector_store config requires url, host, or path")

    scroll_filter = None
    if user_id:
        scroll_filter = models.Filter(
            must=[models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id))]
        )

    records: list[MemoryRecord] = []
    offset = None
    with closing(client):
        if not client.collection_exists(collection_name):
            return []
        while True:
            points, offset = client.scroll(
                collection_name=collection_name,
                scroll_filter=scroll_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            for pt in points:
                payload = dict(pt.payload or {})
                text = str(payload.get("data") or payload.get("memory") or "")
                created_at = payload.get("created_at")
                updated_at = payload.get("updated_at")
                meta = {
                    k: v
                    for k, v in payload.items()
                    if k not in ("data", "memory", "created_at", "updated_at")
                }
                records.append(
                    MemoryRecord(
                        id=str(pt.id),
                        memory=text,
                        created_at=str(created_at) if created_at is not None else None,
                        updated_at=str(updated_at) if updated_at is not None else None,
                        metadata=meta,
                        vector=_extract_qdrant_dense_vector(pt.vector),
                    )
                )
            if offset is None:
                break
    return records


def _fetch_records(
    config: dict[str, Any],
    *,
    user_id: str | None = None,
    collection: str | None = None,
) -> tuple[list[MemoryRecord], list[str]]:
    """Fetch memories for maintenance. Returns ``(records, warnings)``."""
    warnings: list[str] = []
    mode = config.get("mode", "platform")
    vs = config.get("oss", {}).get("vector_store", {}) if mode == "oss" else {}
    provider = str(vs.get("provider") or "qdrant").strip().lower() if isinstance(vs, dict) else ""

    if mode == "oss" and provider == "qdrant":
        vs_cfg = dict(vs.get("config", {}))
        records = _fetch_records_from_qdrant(vs_cfg, user_id=user_id, collection=collection)
        return records, warnings

    # Non-Qdrant fallback: fetch without raw vectors and warn that Stage 2 will be skipped.
    warnings.append(
        "Raw dense vectors are unavailable for this backend mode; Stage 2 vector clustering will be skipped."
    )
    backend = _create_default_backend(config)
    try:
        effective_uid = user_id or config.get("user_id") or _DEFAULT_USER_ID
        if hasattr(backend, "list_memories"):
            raw = backend.list_memories(user_id=effective_uid, limit=10000, offset=0)
            items = raw.get("results", []) if isinstance(raw, dict) else []
        else:
            items = []
        records = [
            MemoryRecord(
                id=str(item.get("id", "")),
                memory=str(item.get("memory") or item.get("data") or ""),
                created_at=item.get("created_at"),
                updated_at=item.get("updated_at"),
                metadata=dict(item.get("metadata") or {}),
                vector=None,
            )
            for item in items
            if item.get("id")
        ]
        return records, warnings
    finally:
        backend.close()


# ---------------------------------------------------------------------------
# High-level orchestration
# ---------------------------------------------------------------------------


def build_maintain_plan(
    *,
    records: Sequence[MemoryRecord] | None = None,
    config: dict[str, Any] | None = None,
    hermes_home: Path | str | None = None,
    user_id: str | None = None,
    collection: str | None = None,
    cluster_threshold: float = 0.88,
    max_cluster_size: int = 10,
    no_llm: bool = False,
    llm_fn: Callable[[str], str] | None = None,
) -> MaintainPlan:
    """Build a MaintainPlan (Stage 1 exact dedup + optional Stage 2 vector/LLM clustering)."""
    warnings: list[str] = []
    effective_config = config
    if effective_config is None and records is None:
        effective_config = load_maintain_config(hermes_home=hermes_home)

    if effective_config and collection:
        # Apply collection override without mutating caller's dict.
        effective_config = json.loads(json.dumps(effective_config))
        effective_config.setdefault("oss", {}).setdefault("vector_store", {}).setdefault("config", {})[
            "collection_name"
        ] = collection

    if is_local_qdrant_config(effective_config):
        warnings.append(
            "Local Qdrant file-mode storage detected (oss.vector_store.config.path). "
            "Stop any active Hermes sessions before running with --apply to avoid storage lock conflicts."
        )

    if records is None:
        assert effective_config is not None
        effective_uid = user_id or effective_config.get("user_id")
        loaded_records, fetch_warnings = _fetch_records(
            effective_config, user_id=effective_uid, collection=collection
        )
        warnings.extend(fetch_warnings)
    else:
        loaded_records = list(records)

    records_by_id = {r.id: r for r in loaded_records}

    # Stage 1: Exact normalized deduplication.
    surviving, exact_actions, exact_groups = find_exact_duplicates(loaded_records)

    # Stage 2: Vector clustering + LLM suggestions.
    semantic_actions: list[MaintainAction] = []
    clusters_evaluated = 0
    clusters_skipped = 0

    if not no_llm:
        clusters = cluster_records(
            surviving,
            threshold=cluster_threshold,
            max_cluster_size=max_cluster_size,
        )
        if clusters:
            active_llm_fn = llm_fn
            if active_llm_fn is None and effective_config is not None:
                active_llm_fn = _build_default_llm_fn(effective_config)
            if active_llm_fn is None:
                warnings.append(
                    f"Found {len(clusters)} similar cluster(s), but no LLM is configured; skipping Stage 2."
                )
                clusters_skipped = len(clusters)
            else:
                for cluster in clusters:
                    clusters_evaluated += 1
                    try:
                        prompt = build_cluster_prompt(cluster)
                        raw_resp = active_llm_fn(prompt)
                        parsed = parse_cluster_actions(raw_resp, cluster)
                        semantic_actions.extend(parsed)
                    except Exception as exc:
                        clusters_skipped += 1
                        logger.warning(
                            "Skipping cluster of %d memories due to LLM/parse error: %s",
                            len(cluster),
                            exc,
                        )

    return MaintainPlan(
        total_records=len(loaded_records),
        exact_duplicate_groups=exact_groups,
        clusters_evaluated=clusters_evaluated,
        clusters_skipped=clusters_skipped,
        actions=[*exact_actions, *semantic_actions],
        warnings=warnings,
        records_by_id=records_by_id,
    )


def run_maintain(
    *,
    records: Sequence[MemoryRecord] | None = None,
    config: dict[str, Any] | None = None,
    hermes_home: Path | str | None = None,
    user_id: str | None = None,
    collection: str | None = None,
    cluster_threshold: float = 0.88,
    max_cluster_size: int = 10,
    no_llm: bool = False,
    apply: bool = False,
    report_path: Path | str | None = None,
    llm_fn: Callable[[str], str] | None = None,
    update_fn: Callable[[str, str], Any] | None = None,
    delete_fn: Callable[[str], Any] | None = None,
) -> MaintainResult:
    """Run the full 3-stage maintenance pipeline."""
    effective_config = config
    if effective_config is None and (records is None or (apply and (update_fn is None or delete_fn is None))):
        effective_config = load_maintain_config(hermes_home=hermes_home)

    if effective_config and collection:
        effective_config = json.loads(json.dumps(effective_config))
        effective_config.setdefault("oss", {}).setdefault("vector_store", {}).setdefault("config", {})[
            "collection_name"
        ] = collection

    plan = build_maintain_plan(
        records=records,
        config=effective_config,
        hermes_home=hermes_home,
        user_id=user_id,
        collection=collection,
        cluster_threshold=cluster_threshold,
        max_cluster_size=max_cluster_size,
        no_llm=no_llm,
        llm_fn=llm_fn,
    )
    report_md = format_plan_markdown(plan)

    if report_path is not None:
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report_md, encoding="utf-8")

    if not apply:
        return MaintainResult(plan=plan, applied=False, report_markdown=report_md)

    if not plan.mutating_actions:
        return MaintainResult(plan=plan, applied=False, report_markdown=report_md)

    owned_backend = None
    try:
        if update_fn is None or delete_fn is None:
            if effective_config is None:
                raise ValueError("Cannot apply changes without update_fn/delete_fn or config")
            owned_backend = _create_default_backend(effective_config)
            if update_fn is None:
                update_fn = owned_backend.update
            if delete_fn is None:
                delete_fn = owned_backend.delete

        return apply_maintain_plan(
            plan,
            update_fn=update_fn,
            delete_fn=delete_fn,
            hermes_home=hermes_home,
        )
    finally:
        if owned_backend is not None:
            owned_backend.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hermes-mem0-maintain",
        description="Lightweight memory maintenance: exact dedup, vector clustering, and safe apply.",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--dry-run",
        dest="apply",
        action="store_false",
        help="Preview maintenance plan without mutating memories (default).",
    )
    mode_group.add_argument(
        "--apply",
        dest="apply",
        action="store_true",
        help="Apply planned updates/deletes after saving a rollback snapshot.",
    )
    parser.set_defaults(apply=False)

    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip interactive confirmation prompt when --apply is used.",
    )
    parser.add_argument(
        "--report",
        dest="report_path",
        default=None,
        help="Optional file path to save the Markdown report.",
    )
    parser.add_argument(
        "--cluster-threshold",
        type=float,
        default=0.88,
        help="Cosine similarity threshold for Stage 2 clustering (default: 0.88).",
    )
    parser.add_argument(
        "--max-cluster-size",
        type=int,
        default=10,
        help="Maximum memories per semantic cluster (default: 10).",
    )
    parser.add_argument(
        "--user-id",
        default=None,
        help="Optional user_id override (otherwise resolved from config).",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="Optional Qdrant collection override (useful for testing).",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip Stage 2 LLM clustering and run Stage 1 exact deduplication only.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    config = load_maintain_config()
    if args.collection:
        config.setdefault("oss", {}).setdefault("vector_store", {}).setdefault("config", {})[
            "collection_name"
        ] = args.collection

    plan = build_maintain_plan(
        config=config,
        user_id=args.user_id,
        collection=args.collection,
        cluster_threshold=args.cluster_threshold,
        max_cluster_size=args.max_cluster_size,
        no_llm=args.no_llm,
    )
    report_md = format_plan_markdown(plan)
    sys.stdout.write(report_md)

    if args.report_path:
        out = Path(args.report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report_md, encoding="utf-8")

    if not args.apply or not plan.mutating_actions:
        return 0

    if not args.yes:
        prompt = (
            f"\nApply {plan.delete_count} delete(s) and {plan.merge_count} merge(s)? [y/N]: "
        )
        try:
            answer = input(prompt).strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            sys.stdout.write("Aborted. No memories were modified.\n")
            return 0

    backend = _create_default_backend(config)
    try:
        result = apply_maintain_plan(
            plan,
            update_fn=backend.update,
            delete_fn=backend.delete,
        )
    finally:
        backend.close()

    sys.stdout.write(
        f"\nApplied maintenance plan. Backup: {result.backup_path}\n"
        f"Updated: {len(result.updated_ids)}, Deleted: {len(result.deleted_ids)}, Errors: {len(result.errors)}\n"
    )
    for err in result.errors:
        sys.stderr.write(f"ERROR: {err}\n")
    return 1 if result.errors else 0


if __name__ == "__main__":
    sys.exit(main())
