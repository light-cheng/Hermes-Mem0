"""Unit tests for Phase 3: P2-7 agent_workspace weighting & P2-8 BM25 hybrid search."""

from __future__ import annotations

import contextvars
import importlib
import importlib.util
import json
import sys
import threading
import types
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def plugin(monkeypatch, tmp_path):
    def spawn(target, *, name):
        return threading.Thread(target=contextvars.copy_context().run, args=(target,), name=name)

    def atomic_write_text(path, value, *, mode):
        path.write_text(value)
        path.chmod(mode)

    modules = {
        "agent.memory_provider": {
            "MemoryProvider": object,
            "spawn_context_thread": spawn,
            "PRE_COMPRESS_CHECKPOINT_API_VERSION": 2,
        },
        "agent.secret_scope": {"get_secret": lambda key, default="": default},
        "tools.registry": {"tool_error": lambda message: json.dumps({"error": message})},
        "utils": {
            "read_json_or_empty": lambda path: json.loads(path.read_text()) if path.exists() else {},
            "atomic_json_write": lambda path, value, **kwargs: atomic_write_text(path, json.dumps(value), **kwargs),
            "atomic_write_text": atomic_write_text,
        },
        "hermes_constants": {"get_hermes_home": lambda: tmp_path},
    }
    for name, values in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location("test_p2_mem0", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.atexit, "register", lambda *args: None)
    yield module
    for name in list(sys.modules):
        if name.startswith("test_p2_mem0."):
            monkeypatch.delitem(sys.modules, name)


def _make_provider(plugin, monkeypatch, cfg: dict, *, workspace: str | None = None, search_results: list | None = None):
    monkeypatch.setattr(plugin, "_load_config", lambda: dict(cfg))
    provider = plugin.Mem0MemoryProvider()
    backend = Mock()
    backend.search.return_value = list(search_results or [])
    backend.add.return_value = {"event_id": "evt-1"}
    backend.health_stats.return_value = {
        "backend_ok": True,
        "collection": "mem0_test",
        "total_memories": 5,
        "error": None,
    }
    monkeypatch.setattr(provider, "_create_backend", lambda: backend)
    init_kwargs = {"platform": "cli"}
    if workspace is not None:
        init_kwargs["agent_workspace"] = workspace
    provider.initialize("test-session", **init_kwargs)
    return provider, backend


# ---------------------------------------------------------------------------
# P2-7: agent_workspace normalization, metadata attachment, and light boost
# ---------------------------------------------------------------------------


def test_workspace_normalization_and_add_metadata(plugin, monkeypatch, tmp_path):
    repo_root = tmp_path / "Hermes-Mem0"
    nested = repo_root / "src" / "deep"
    nested.mkdir(parents=True)
    (repo_root / ".git").mkdir()

    provider, backend = _make_provider(plugin, monkeypatch, {"add_dedup_threshold": 0.0}, workspace=str(nested))
    try:
        assert provider._workspace == "hermes-mem0"
        provider.handle_tool_call("mem0_add", {"content": "Uses uv for Python builds"})
        backend.add.assert_called_once()
        meta = backend.add.call_args.kwargs["metadata"]
        assert meta["channel"] == "cli"
        assert meta["workspace"] == "hermes-mem0"

        status = json.loads(provider.handle_tool_call("mem0_status", {}))
        assert status["workspace"] == "hermes-mem0"
        assert status["hybrid_search"] is False
    finally:
        provider.shutdown()


def test_workspace_home_and_empty_omitted_from_metadata(plugin, monkeypatch):
    for ws in (None, "", str(Path.home()), "/"):
        provider, backend = _make_provider(plugin, monkeypatch, {"add_dedup_threshold": 0.0}, workspace=ws)
        try:
            assert provider._workspace == ""
            provider.handle_tool_call("mem0_add", {"content": "Global preference"})
            meta = backend.add.call_args.kwargs["metadata"]
            assert "workspace" not in meta
            assert meta["channel"] == "cli"
        finally:
            provider.shutdown()


def test_workspace_boost_reranks_prefetch_and_keeps_global_visible(plugin, monkeypatch, tmp_path):
    proj_a = tmp_path / "Project-A"
    proj_a.mkdir()
    results = [
        {"id": "1", "memory": "Project B note", "score": 0.72, "metadata": {"workspace": "project-b"}},
        {"id": "2", "memory": "Global personal preference", "score": 0.71, "metadata": {"channel": "cli"}},
        {"id": "3", "memory": "Project A architecture", "score": 0.68, "metadata": {"workspace": "project-a"}},
    ]
    # 0.68 * 1.1 = 0.748 > 0.72 > 0.71
    provider, backend = _make_provider(
        plugin,
        monkeypatch,
        {"workspace_boost": 1.1, "prefetch_min_score": 0.35},
        workspace=str(proj_a),
        search_results=results,
    )
    try:
        body = provider.prefetch("architecture preference")
        # Never hard-filter by workspace in backend filters
        assert backend.search.call_args.kwargs["filters"] == {"user_id": provider._user_id}
        assert "Project A architecture" in body
        assert "Project B note" in body
        assert "Global personal preference" in body
        assert body.index("Project A architecture") < body.index("Project B note")
        assert body.index("Project B note") < body.index("Global personal preference")
    finally:
        provider.shutdown()


def test_workspace_boost_does_not_lift_low_score_over_prefetch_min_score(plugin, monkeypatch, tmp_path):
    proj_a = tmp_path / "Project-A"
    proj_a.mkdir()
    results = [
        # Raw score 0.33 < 0.35 even though 0.33 * 1.5 = 0.495 >= 0.35
        {"id": "low", "memory": "Noisy Project A fragment", "score": 0.33, "metadata": {"workspace": "project-a"}},
        {"id": "ok", "memory": "Relevant global fact", "score": 0.50, "metadata": {}},
    ]
    provider, _ = _make_provider(
        plugin,
        monkeypatch,
        {"workspace_boost": 1.5, "prefetch_min_score": 0.35},
        workspace=str(proj_a),
        search_results=results,
    )
    try:
        body = provider.prefetch("something")
        assert "Noisy Project A fragment" not in body
        assert "Relevant global fact" in body
        assert provider._last_recall_count == 1
    finally:
        provider.shutdown()


def test_workspace_boost_reranks_tool_search_and_preserves_raw_score(plugin, monkeypatch, tmp_path):
    proj_a = tmp_path / "Project-A"
    proj_a.mkdir()
    results = [
        {"id": "b1", "memory": "Project B fact", "score": 0.74, "metadata": {"workspace": "project-b"}},
        {"id": "a1", "memory": "Project A fact", "score": 0.70, "metadata": {"workspace": "project-a"}},
        {"id": "g1", "memory": "Global fact", "score": 0.65, "metadata": {}},
    ]
    provider, _ = _make_provider(
        plugin,
        monkeypatch,
        {"workspace_boost": 1.1},
        workspace=str(proj_a),
        search_results=results,
    )
    try:
        payload = json.loads(provider.handle_tool_call("mem0_search", {"query": "fact"}))
        ids = [item["id"] for item in payload["results"]]
        assert ids == ["a1", "b1", "g1"]
        # Raw score remains readable and unmutated
        assert payload["results"][0]["score"] == 0.70
        assert results[1]["score"] == 0.70
    finally:
        provider.shutdown()


def test_workspace_boost_disabled_at_1_0_and_clamped_below_1(plugin, monkeypatch, tmp_path):
    proj_a = tmp_path / "Project-A"
    proj_a.mkdir()
    results = [
        {"id": "b1", "memory": "Project B fact", "score": 0.74, "metadata": {"workspace": "project-b"}},
        {"id": "a1", "memory": "Project A fact", "score": 0.70, "metadata": {"workspace": "project-a"}},
    ]
    provider, _ = _make_provider(
        plugin,
        monkeypatch,
        {"workspace_boost": 0.5},
        workspace=str(proj_a),
        search_results=results,
    )
    try:
        assert provider._workspace_boost == 1.0
        payload = json.loads(provider.handle_tool_call("mem0_search", {"query": "fact"}))
        assert [item["id"] for item in payload["results"]] == ["b1", "a1"]
    finally:
        provider.shutdown()


# ---------------------------------------------------------------------------
# P2-8: BM25 tokenization, fusion, and OSSBackend hybrid search
# ---------------------------------------------------------------------------


def test_tokenize_for_bm25_identifiers_flags_codes_and_cjk(plugin):
    bm25 = importlib.import_module(f"{plugin.__name__}._bm25")

    tokens = bm25.tokenize_for_bm25("Run hermes-mem0 --dry-run with bge-m3 on ERR_4012.")
    assert "hermes-mem0" in tokens
    assert "hermes" in tokens
    assert "mem0" in tokens
    assert "--dry-run" in tokens
    assert "dry" in tokens
    assert "run" in tokens
    assert "bge-m3" in tokens
    assert "bge" in tokens
    assert "m3" in tokens
    assert "err_4012" in tokens
    assert "err" in tokens
    assert "4012" in tokens

    cjk_tokens = bm25.tokenize_for_bm25("偏好使用记忆检索系统")
    assert "记" in cjk_tokens
    assert "忆" in cjk_tokens
    assert "记忆" in cjk_tokens
    assert "检索" in cjk_tokens
    assert "记忆检索" not in cjk_tokens  # bigrams only

    assert bm25.tokenize_for_bm25("") == []


def test_fuse_dense_and_bm25_boosts_exact_and_rescues_missed_hits(plugin):
    bm25 = importlib.import_module(f"{plugin.__name__}._bm25")

    corpus = [
        {"id": "d1", "memory": "General notes about database backups and weekly cron jobs"},
        {"id": "d2", "memory": "Project codename hermes-mem0 uses bge-m3 embeddings"},
        {"id": "d3", "memory": "Fix ERR_4012 by passing --dry-run before applying migration"},
        {"id": "d4", "memory": "User prefers dark mode in editors"},
        {"id": "d5", "memory": "Uses zsh and tmux on macOS"},
        {"id": "d6", "memory": "Daily standup starts at 10am"},
    ]
    # Dense search missed d3 completely and ranked d1 slightly above d2
    dense = [
        {"id": "d1", "memory": corpus[0]["memory"], "score": 0.62},
        {"id": "d2", "memory": corpus[1]["memory"], "score": 0.58},
    ]

    fused = bm25.fuse_dense_and_bm25("ERR_4012 --dry-run hermes-mem0", dense, corpus, top_k=5)
    by_id = {r["id"]: r for r in fused}

    # d3 was NOT in dense results, but exact lexical hit should rescue it
    assert "d3" in by_id
    assert by_id["d3"]["score"] >= 0.40 + 0.35 * 0.40

    # d2 had lexical match ("hermes-mem0"), so its score is boosted above raw 0.58
    assert by_id["d2"]["score"] > 0.58

    # d1 had no lexical overlap, so it keeps its original dense score
    assert by_id["d1"]["score"] == 0.62

    # Caller dicts must not be mutated
    assert dense[0]["score"] == 0.62
    assert dense[1]["score"] == 0.58
    assert "score" not in corpus[2]

    # Output is sorted descending by fused score
    scores = [r["score"] for r in fused]
    assert scores == sorted(scores, reverse=True)


def test_oss_backend_hybrid_search_fuses_and_falls_back_cleanly(plugin):
    backend_mod = importlib.import_module(f"{plugin.__name__}._backend")

    oss = object.__new__(backend_mod.OSSBackend)
    oss._lock = nullcontext()
    oss._closed = False
    oss._memory = Mock()

    oss._memory.search.return_value = {
        "results": [
            {"id": "m1", "memory": "Likes coffee in the morning", "score": 0.55},
        ]
    }
    oss._memory.get_all.return_value = {
        "results": [
            {"id": "m1", "memory": "Likes coffee in the morning"},
            {"id": "m2", "memory": "Encountered ERR_4012 during Qdrant migration"},
            {"id": "m3", "memory": "Prefers pytest for unit tests"},
            {"id": "m4", "memory": "Uses macOS for development"},
        ]
    }

    # hybrid=False: dense only, does NOT call get_all
    dense_only = oss.search("ERR_4012", filters={"user_id": "test-user"}, top_k=5, hybrid=False)
    assert [r["id"] for r in dense_only] == ["m1"]
    oss._memory.get_all.assert_not_called()
    assert oss._memory.search.call_args.kwargs["top_k"] == 5

    # hybrid=True: fetches candidate_k=max(top_k*2, 20) and fuses with get_all corpus
    oss._memory.search.reset_mock()
    hybrid_res = oss.search("ERR_4012", filters={"user_id": "test-user"}, top_k=5, hybrid=True)
    assert oss._memory.search.call_args.kwargs["top_k"] == 20
    oss._memory.get_all.assert_called_once_with(filters={"user_id": "test-user"}, top_k=2000)
    assert any(r["id"] == "m2" for r in hybrid_res)

    # Fallback when get_all raises
    oss._memory.get_all.side_effect = RuntimeError("qdrant scroll timeout")
    fallback_res = oss.search("ERR_4012", filters={"user_id": "test-user"}, top_k=5, hybrid=True)
    assert [r["id"] for r in fallback_res] == ["m1"]

    # Fallback when user_id is missing from filters
    oss._memory.get_all.reset_mock()
    no_user_res = oss.search("ERR_4012", filters={}, top_k=5, hybrid=True)
    assert [r["id"] for r in no_user_res] == ["m1"]
    oss._memory.get_all.assert_not_called()


def test_provider_passes_hybrid_search_flag_and_exposes_in_status(plugin, monkeypatch):
    provider, backend = _make_provider(
        plugin,
        monkeypatch,
        {"hybrid_search": True},
        search_results=[{"id": "1", "memory": "Exact match fact", "score": 0.8}],
    )
    try:
        provider.handle_tool_call("mem0_search", {"query": "exact"})
        assert backend.search.call_args.kwargs["hybrid"] is True

        status = json.loads(provider.handle_tool_call("mem0_status", {}))
        assert status["hybrid_search"] is True
    finally:
        provider.shutdown()
