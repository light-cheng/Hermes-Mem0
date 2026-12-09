"""Unit tests for P1-5 lightweight memory maintenance (_maintain.py)."""

from __future__ import annotations

import importlib
import importlib.util
import json
import stat
import subprocess
import sys
import types
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load_maintain():
    spec = importlib.util.spec_from_file_location("hermes_mem0_maintain", ROOT / "_maintain.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


maintain = _load_maintain()
MemoryRecord = maintain.MemoryRecord
MaintainAction = maintain.MaintainAction
MaintainPlan = maintain.MaintainPlan


# ---------------------------------------------------------------------------
# Stage 1: Exact normalized deduplication
# ---------------------------------------------------------------------------


def test_normalize_memory_text_nfc_whitespace_case_and_punctuation():
    decomposed = unicodedata.normalize("NFD", "Cafe\u0301   Uses   UV!!!")
    composed = unicodedata.normalize("NFC", "café uses uv。")
    assert maintain.normalize_memory_text(decomposed) == "café uses uv"
    assert maintain.normalize_memory_text(composed) == "café uses uv"
    assert maintain.normalize_memory_text("  Hello\t\nWorld...？！；： ") == "hello world"


def test_exact_dedup_keeps_newest_by_updated_at_then_created_at_then_last_seen():
    records = [
        # Group 1: updated_at decides winner (m2 is newest)
        MemoryRecord(
            id="m1",
            memory="User prefers uv for Python.",
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-01-02T00:00:00Z",
        ),
        MemoryRecord(
            id="m2",
            memory="  user   prefers   UV for python!! ",
            created_at="2026-01-01T00:00:00Z",
            updated_at="2026-03-01T12:00:00Z",
        ),
        MemoryRecord(
            id="m3",
            memory="User prefers uv for Python。",
            created_at="2026-02-01T00:00:00Z",
            updated_at=None,
        ),
        # Group 2: no timestamps -> last seen wins (m5)
        MemoryRecord(id="m4", memory="Café lover!"),
        MemoryRecord(id="m5", memory=unicodedata.normalize("NFD", "cafe\u0301   lover")),
        # Unique record
        MemoryRecord(id="m6", memory="Lives in Tokyo"),
    ]

    surviving, actions, dup_groups = maintain.find_exact_duplicates(records)

    assert dup_groups == 2
    assert [r.id for r in surviving] == ["m2", "m5", "m6"]
    assert len(actions) == 3
    by_deleted_id = {a.id: a for a in actions}
    assert set(by_deleted_id) == {"m1", "m3", "m4"}
    assert by_deleted_id["m1"].keep_id == "m2"
    assert by_deleted_id["m3"].keep_id == "m2"
    assert by_deleted_id["m4"].keep_id == "m5"
    assert all(a.action == "delete" and a.reason == "exact_duplicate" for a in actions)


# ---------------------------------------------------------------------------
# Stage 2: Vector cosine clustering
# ---------------------------------------------------------------------------


def test_cluster_records_groups_similar_and_separates_dissimilar():
    records = [
        MemoryRecord(id="a1", memory="Prefers dark mode", vector=[1.0, 0.0, 0.0]),
        MemoryRecord(id="a2", memory="Likes dark theme", vector=[0.99, 0.1, 0.0]),
        MemoryRecord(id="b1", memory="Uses Neovim", vector=[0.0, 1.0, 0.0]),
        MemoryRecord(id="b2", memory="Edits code in Neovim", vector=[0.05, 0.99, 0.0]),
        MemoryRecord(id="c1", memory="Unique topic", vector=[0.0, 0.0, 1.0]),
        # Invalid/missing vectors must be ignored safely
        MemoryRecord(id="no_vec", memory="No vector", vector=None),
        MemoryRecord(id="empty_vec", memory="Empty vector", vector=[]),
        MemoryRecord(id="zero_vec", memory="Zero vector", vector=[0.0, 0.0, 0.0]),
    ]

    clusters = maintain.cluster_records(records, threshold=0.88, max_cluster_size=10)
    cluster_id_sets = [set(r.id for r in c) for c in clusters]

    assert len(clusters) == 2
    assert {"a1", "a2"} in cluster_id_sets
    assert {"b1", "b2"} in cluster_id_sets


def test_cluster_records_respects_max_cluster_size():
    # 7 nearly identical vectors with max_cluster_size=3 -> chunks of 3, 3 (remaining 1 is singleton)
    records = [
        MemoryRecord(id=f"r{i}", memory=f"fact {i}", vector=[1.0, 0.01 * i, 0.0])
        for i in range(7)
    ]

    clusters = maintain.cluster_records(records, threshold=0.95, max_cluster_size=3)

    assert len(clusters) == 2
    assert all(2 <= len(c) <= 3 for c in clusters)
    all_ids = [r.id for c in clusters for r in c]
    assert len(all_ids) == len(set(all_ids))  # no duplicate assignment


# ---------------------------------------------------------------------------
# Stage 2: LLM JSON parsing & hallucinated ID rejection
# ---------------------------------------------------------------------------


def test_parse_cluster_actions_plain_and_fenced_json():
    cluster = [
        MemoryRecord(id="m1", memory="User uses Python 3.11"),
        MemoryRecord(id="m2", memory="User upgraded to Python 3.12"),
        MemoryRecord(id="m3", memory="User likes pytest"),
    ]

    plain_json = json.dumps([
        {
            "action": "merge",
            "keep_id": "m2",
            "delete_ids": ["m1"],
            "merged_text": "User uses Python 3.12 (upgraded from 3.11).",
            "reason": "newer version supersedes older",
        },
        {"action": "keep", "id": "m3"},
    ])
    actions = maintain.parse_cluster_actions(plain_json, cluster)
    assert len(actions) == 2
    assert actions[0].action == "merge"
    assert actions[0].keep_id == "m2"
    assert actions[0].delete_ids == ["m1"]
    assert actions[0].merged_text == "User uses Python 3.12 (upgraded from 3.11)."
    assert actions[1].action == "keep"
    assert actions[1].id == "m3"

    fenced_json = f'Here is the plan:\n```json\n{{"actions": [{{"action": "delete", "id": "m1", "reason": "outdated"}}]}}\n```'
    fenced_actions = maintain.parse_cluster_actions(fenced_json, cluster)
    assert len(fenced_actions) == 1
    assert fenced_actions[0].action == "delete"
    assert fenced_actions[0].id == "m1"
    assert fenced_actions[0].reason == "outdated"


def test_parse_cluster_actions_rejects_hallucinated_ids():
    cluster = [
        MemoryRecord(id="m1", memory="Fact A"),
        MemoryRecord(id="m2", memory="Fact B"),
    ]
    raw = json.dumps([
        {"action": "delete", "id": "hallucinated-999", "reason": "bad"},
        {
            "action": "merge",
            "keep_id": "m1",
            "delete_ids": ["m2", "hallucinated-888"],
            "merged_text": "Merged AB",
            "reason": "contains fake id",
        },
        {
            "action": "merge",
            "keep_id": "hallucinated-777",
            "delete_ids": ["m1"],
            "merged_text": "Merged",
            "reason": "fake keep_id",
        },
        {"action": "keep", "id": "hallucinated-666"},
        {"action": "delete", "id": "m2", "reason": "valid delete"},
    ])

    actions = maintain.parse_cluster_actions(raw, cluster)
    assert len(actions) == 1
    assert actions[0].action == "delete"
    assert actions[0].id == "m2"


def test_invalid_llm_json_fails_safe_and_skips_cluster():
    records = [
        MemoryRecord(id="m1", memory="Likes coffee", vector=[1.0, 0.0]),
        MemoryRecord(id="m2", memory="Drinks espresso", vector=[0.98, 0.1]),
    ]

    result = maintain.run_maintain(
        records=records,
        llm_fn=lambda _prompt: "not valid json {{{",
        apply=False,
    )

    assert result.plan.clusters_evaluated == 1
    assert result.plan.clusters_skipped == 1
    assert result.plan.mutating_actions == []


# ---------------------------------------------------------------------------
# Stage 3: Dry-run, report, backup snapshot before apply, partial failures
# ---------------------------------------------------------------------------


def test_dry_run_performs_zero_mutations_and_produces_markdown_report(tmp_path):
    records = [
        MemoryRecord(id="d1", memory="Prefers dark mode.", updated_at="2026-01-01T00:00:00Z"),
        MemoryRecord(id="d2", memory="prefers dark mode", updated_at="2026-02-01T00:00:00Z"),
        MemoryRecord(id="s1", memory="Uses Python 3.11", vector=[1.0, 0.0]),
        MemoryRecord(id="s2", memory="Switched to Python 3.12", vector=[0.99, 0.05]),
    ]
    updates: list[tuple[str, str]] = []
    deletes: list[str] = []
    report_file = tmp_path / "report.md"

    def fake_llm(_prompt: str) -> str:
        return json.dumps([
            {
                "action": "merge",
                "keep_id": "s2",
                "delete_ids": ["s1"],
                "merged_text": "Uses Python 3.12 (switched from 3.11).",
                "reason": "newer fact supersedes older",
            }
        ])

    result = maintain.run_maintain(
        records=records,
        llm_fn=fake_llm,
        update_fn=lambda mid, txt: updates.append((mid, txt)),
        delete_fn=lambda mid: deletes.append(mid),
        hermes_home=tmp_path,
        apply=False,
        report_path=report_file,
    )

    assert result.applied is False
    assert result.backup_path is None
    assert updates == []
    assert deletes == []
    assert not (tmp_path / "backups").exists()
    assert "# Mem0 Memory Maintenance Plan" in result.report_markdown
    assert "Stage 1: Exact Normalized Duplicates" in result.report_markdown
    assert "Stage 2: Semantic Merge & Delete Suggestions" in result.report_markdown
    assert "`d1`" in result.report_markdown
    assert "Uses Python 3.12 (switched from 3.11)." in result.report_markdown
    assert report_file.read_text(encoding="utf-8") == result.report_markdown


def test_apply_writes_backup_snapshot_before_mutations_and_handles_partial_failure(tmp_path):
    records = [
        MemoryRecord(id="d1", memory="Fact dup", updated_at="2026-01-01T00:00:00Z"),
        MemoryRecord(id="d2", memory="fact dup!", updated_at="2026-02-01T00:00:00Z"),
        MemoryRecord(id="s1", memory="Old editor Vim", vector=[1.0, 0.0, 0.0]),
        MemoryRecord(id="s2", memory="New editor Neovim", vector=[0.99, 0.05, 0.0]),
        MemoryRecord(id="f1", memory="Old DB SQLite", vector=[0.0, 1.0, 0.0]),
        MemoryRecord(id="f2", memory="New DB Postgres", vector=[0.05, 0.99, 0.0]),
    ]

    events: list[str] = []

    def fake_llm(prompt: str) -> str:
        if "s1" in prompt:
            return json.dumps([
                {
                    "action": "merge",
                    "keep_id": "s2",
                    "delete_ids": ["s1"],
                    "merged_text": "Uses Neovim (migrated from Vim).",
                    "reason": "consolidated editor preference",
                }
            ])
        return json.dumps([
            {
                "action": "merge",
                "keep_id": "f2",
                "delete_ids": ["f1"],
                "merged_text": "Uses Postgres.",
                "reason": "consolidated db preference",
            }
        ])

    def fake_update(mem_id: str, text: str) -> None:
        # Verify backup file ALREADY exists before any mutation occurs!
        backups = list((tmp_path / "backups").glob("mem0-maintain-*.json"))
        assert len(backups) == 1
        events.append(f"update:{mem_id}")
        if mem_id == "f2":
            raise RuntimeError("simulated update failure")

    def fake_delete(mem_id: str) -> None:
        backups = list((tmp_path / "backups").glob("mem0-maintain-*.json"))
        assert len(backups) == 1
        events.append(f"delete:{mem_id}")
        if mem_id == "d1":
            raise RuntimeError("simulated delete failure")

    result = maintain.run_maintain(
        records=records,
        llm_fn=fake_llm,
        update_fn=fake_update,
        delete_fn=fake_delete,
        hermes_home=tmp_path,
        apply=True,
    )

    assert result.applied is True
    assert result.backup_path is not None
    backup_file = Path(result.backup_path)
    assert backup_file.exists()
    assert stat.S_IMODE(backup_file.stat().st_mode) == 0o600

    snapshot = json.loads(backup_file.read_text(encoding="utf-8"))
    snapshot_ids = {r["id"] for r in snapshot["records"]}
    assert snapshot_ids == {"d1", "d2", "s1", "s2", "f1", "f2"}

    # d1 delete failed -> recorded in errors, execution continued to s2 merge & f2 merge
    # s2 merge succeeded -> s2 updated, s1 deleted
    # f2 merge update failed -> f1 MUST NOT be deleted (data safety!)
    assert result.updated_ids == ["s2"]
    assert result.deleted_ids == ["s1"]
    assert "delete:f1" not in events
    assert len(result.errors) == 2
    assert any("d1" in e for e in result.errors)
    assert any("f2" in e for e in result.errors)


def test_local_qdrant_file_mode_warning_and_no_llm_flag():
    local_cfg = {
        "mode": "oss",
        "oss": {
            "vector_store": {
                "provider": "qdrant",
                "config": {"path": "/tmp/qdrant_local", "collection_name": "mem0_test"},
            }
        },
    }
    remote_cfg = {
        "mode": "oss",
        "oss": {
            "vector_store": {
                "provider": "qdrant",
                "config": {"url": "http://127.0.0.1:6333", "collection_name": "mem0_test"},
            }
        },
    }
    assert maintain.is_local_qdrant_config(local_cfg) is True
    assert maintain.is_local_qdrant_config(remote_cfg) is False

    records = [
        MemoryRecord(id="a", memory="Alpha", vector=[1.0, 0.0]),
        MemoryRecord(id="b", memory="Alpha variant", vector=[0.99, 0.01]),
    ]
    llm_called = False

    def fail_if_called(_prompt: str) -> str:
        nonlocal llm_called
        llm_called = True
        return "[]"

    plan = maintain.build_maintain_plan(
        records=records,
        config=local_cfg,
        no_llm=True,
        llm_fn=fail_if_called,
    )
    assert llm_called is False
    assert plan.clusters_evaluated == 0
    assert any("Local Qdrant file-mode" in w for w in plan.warnings)


def test_cli_arg_parser_flags():
    parser = maintain.build_arg_parser()

    default_args = parser.parse_args([])
    assert default_args.apply is False
    assert default_args.yes is False
    assert default_args.cluster_threshold == pytest.approx(0.88)
    assert default_args.max_cluster_size == 10
    assert default_args.no_llm is False

    apply_args = parser.parse_args([
        "--apply",
        "--yes",
        "--report",
        "/tmp/out.md",
        "--cluster-threshold",
        "0.91",
        "--max-cluster-size",
        "5",
        "--user-id",
        "test-user",
        "--collection",
        "mem0_test",
        "--no-llm",
    ])
    assert apply_args.apply is True
    assert apply_args.yes is True
    assert apply_args.report_path == "/tmp/out.md"
    assert apply_args.cluster_threshold == pytest.approx(0.91)
    assert apply_args.max_cluster_size == 5
    assert apply_args.user_id == "test-user"
    assert apply_args.collection == "mem0_test"
    assert apply_args.no_llm is True


def test_load_backend_module_standalone_and_package_modes(monkeypatch):
    # Clean any cached standalone synthetic package entries after the test.
    for mod_name in list(sys.modules):
        if mod_name == "_hermes_mem0_standalone" or mod_name.startswith("_hermes_mem0_standalone."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    # 1. Standalone script mode (__package__ == "")
    sys_path_before = list(sys.path)
    monkeypatch.setattr(maintain, "__package__", "")
    try:
        backend_mod = maintain._load_backend_module()
        assert hasattr(backend_mod, "OSSBackend")
        assert hasattr(backend_mod, "PlatformBackend")
        assert hasattr(backend_mod, "SelfHostedBackend")
        assert hasattr(backend_mod, "fuse_dense_and_bm25")
        assert sys.path == sys_path_before

        # Relative sibling imports inside _backend.py (e.g. _oss_providers, _openai_llm) also resolve.
        oss_providers = importlib.import_module("_hermes_mem0_standalone._oss_providers")
        openai_llm = importlib.import_module("_hermes_mem0_standalone._openai_llm")
        assert oss_providers is not None
        assert openai_llm is not None
    finally:
        for mod_name in list(sys.modules):
            if mod_name == "_hermes_mem0_standalone" or mod_name.startswith("_hermes_mem0_standalone."):
                sys.modules.pop(mod_name, None)

    # 2. Package mode (__package__ set)
    pkg_name = "test_pkg_maintain_loader"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(ROOT)]  # type: ignore[attr-defined]
    pkg.__package__ = pkg_name
    monkeypatch.setitem(sys.modules, pkg_name, pkg)

    spec = importlib.util.spec_from_file_location(f"{pkg_name}._maintain", ROOT / "_maintain.py")
    assert spec is not None and spec.loader is not None
    pkg_maintain = importlib.util.module_from_spec(spec)
    pkg_maintain.__package__ = pkg_name
    monkeypatch.setitem(sys.modules, spec.name, pkg_maintain)
    spec.loader.exec_module(pkg_maintain)
    try:
        pkg_backend = pkg_maintain._load_backend_module()
        assert pkg_backend.__name__ == f"{pkg_name}._backend"
        assert hasattr(pkg_backend, "OSSBackend")
    finally:
        for mod_name in list(sys.modules):
            if mod_name == pkg_name or mod_name.startswith(f"{pkg_name}."):
                sys.modules.pop(mod_name, None)


def test_maintain_cli_standalone_help_subprocess():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "_maintain.py"), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    for flag in ("--dry-run", "--apply", "--no-llm", "--cluster-threshold", "--collection"):
        assert flag in proc.stdout
