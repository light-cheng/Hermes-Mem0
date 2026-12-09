"""Unit tests for v0.1.3: Multi-Agent & Group Chat Support."""

from __future__ import annotations

import contextvars
import importlib.util
import json
import stat
import sys
import threading
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def plugin(monkeypatch, tmp_path):
    def spawn(target, *, name):
        return threading.Thread(target=contextvars.copy_context().run, args=(target,), name=name)

    def atomic_write_text(path, value, *, mode=0o600):
        path.write_text(value, encoding="utf-8")
        path.chmod(mode)

    default_home = tmp_path / "default_hermes"
    default_home.mkdir()

    modules = {
        "agent.memory_provider": {
            "MemoryProvider": object,
            "spawn_context_thread": spawn,
            "PRE_COMPRESS_CHECKPOINT_API_VERSION": 2,
        },
        "agent.secret_scope": {"get_secret": lambda key, default="": default},
        "tools.registry": {"tool_error": lambda message: json.dumps({"error": message})},
        "utils": {
            "read_json_or_empty": lambda path: json.loads(path.read_text(encoding="utf-8")) if path.exists() else {},
            "atomic_json_write": lambda path, value, **kwargs: atomic_write_text(path, json.dumps(value), **kwargs),
            "atomic_write_text": atomic_write_text,
        },
        "hermes_constants": {
            "get_hermes_home": lambda: default_home,
            "account_default_hermes_home": lambda: default_home,
        },
    }
    for name, values in modules.items():
        module = types.ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location("test_v013_mem0", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.atexit, "register", lambda *args: None)
    yield module
    for name in list(sys.modules):
        if name.startswith("test_v013_mem0."):
            monkeypatch.delitem(sys.modules, name)


def _make_provider(
    plugin,
    monkeypatch,
    cfg: dict,
    *,
    search_results: list | None = None,
    init_kwargs: dict | None = None,
):
    monkeypatch.setattr(plugin, "_load_config", lambda: dict(cfg))
    provider = plugin.Mem0MemoryProvider()
    backend = Mock()
    backend.search.return_value = list(search_results or [])
    backend.add.return_value = {"event_id": "evt-1"}
    backend.health_stats.return_value = {
        "backend_ok": True,
        "collection": "mem0_test",
        "total_memories": 12,
        "error": None,
    }
    monkeypatch.setattr(provider, "_create_backend", lambda: backend)
    kwargs = {"platform": "telegram"}
    if init_kwargs:
        kwargs.update(init_kwargs)
    provider.initialize("session-1", **kwargs)
    return provider, backend


# ── 1. Automatic agent_id resolution & metadata attachment ───────────────────


def test_agent_id_resolution_precedence(plugin, monkeypatch, tmp_path):
    profile_home = tmp_path / "profiles" / "coder"
    profile_home.mkdir(parents=True)

    # 1) Explicit non-default config agent_id wins over everything.
    p1, _ = _make_provider(
        plugin,
        monkeypatch,
        {"mode": "oss", "user_id": "u1", "agent_id": "custom-agent"},
        init_kwargs={"agent_identity": "identity-bot", "hermes_home": str(profile_home)},
    )
    assert p1._agent_id == "custom-agent"

    # 2) Default "hermes" in config yields to kwargs agent_identity.
    p2, _ = _make_provider(
        plugin,
        monkeypatch,
        {"mode": "oss", "user_id": "u1", "agent_id": "hermes"},
        init_kwargs={"agent_identity": "  planner-bot  ", "hermes_home": str(profile_home)},
    )
    assert p2._agent_id == "planner-bot"

    # 3) Missing/blank agent_identity yields to profile directory name under .../profiles/<name>.
    p3, _ = _make_provider(
        plugin,
        monkeypatch,
        {"mode": "oss", "user_id": "u1", "agent_id": "hermes"},
        init_kwargs={"agent_identity": "   ", "hermes_home": str(profile_home)},
    )
    assert p3._agent_id == "coder"

    # 4) Non-profile hermes_home falls back to _DEFAULT_AGENT_ID ("hermes").
    plain_home = tmp_path / "standalone_home"
    plain_home.mkdir()
    p4, _ = _make_provider(
        plugin,
        monkeypatch,
        {"mode": "oss", "user_id": "u1"},
        init_kwargs={"hermes_home": str(plain_home)},
    )
    assert p4._agent_id == "hermes"


def test_add_attaches_agent_id_to_metadata_and_kwarg(plugin, monkeypatch, tmp_path):
    profile_home = tmp_path / "profiles" / "researcher"
    profile_home.mkdir(parents=True)
    provider, backend = _make_provider(
        plugin,
        monkeypatch,
        {"mode": "oss", "user_id": "u1", "add_dedup_threshold": 0.0},
        init_kwargs={"hermes_home": str(profile_home), "agent_workspace": "/tmp/my-repo"},
    )
    provider.handle_tool_call("mem0_add", {"content": "User prefers concise summaries."})

    backend.add.assert_called_once()
    call_kwargs = backend.add.call_args.kwargs
    assert call_kwargs["agent_id"] == "researcher"
    assert call_kwargs["metadata"]["agent_id"] == "researcher"
    assert call_kwargs["metadata"]["channel"] == "telegram"
    assert call_kwargs["metadata"]["workspace"] == "my-repo"


# ── 2. identity_signature() on uninitialized instance ────────────────────────


def test_identity_signature_uninitialized_and_fault_tolerant(plugin, monkeypatch):
    monkeypatch.setattr(
        plugin,
        "_load_config",
        lambda: {"mode": "oss", "user_id": "alice", "agent_id": "researcher", "agent_scope": "strict"},
    )
    uninit = plugin.Mem0MemoryProvider()
    sig = uninit.identity_signature()
    assert sig == {
        "hermes_mem0.mode": "oss",
        "hermes_mem0.user_id": "alice",
        "hermes_mem0.agent_id": "researcher",
        "hermes_mem0.agent_scope": "strict",
    }
    # Must be JSON-serializable.
    assert json.loads(json.dumps(sig)) == sig

    # When _load_config raises (e.g. unscoped secret), must return safe defaults without raising.
    def _boom():
        raise RuntimeError("unscoped")

    monkeypatch.setattr(plugin, "_load_config", _boom)
    fallback = uninit.identity_signature()
    assert fallback == {
        "hermes_mem0.mode": "platform",
        "hermes_mem0.user_id": "",
        "hermes_mem0.agent_id": "hermes",
        "hermes_mem0.agent_scope": "boost",
    }


# ── 3. Per-agent retrieval scope (boost / global / strict) & combined boost ──


def test_agent_scope_boost_ranks_current_agent_and_respects_min_score(plugin, monkeypatch):
    results = [
        {"id": "other-hi", "memory": "Other agent note", "score": 0.72, "agent_id": "other-bot", "metadata": {}},
        {"id": "mine-meta", "memory": "Current agent note via metadata", "score": 0.68, "metadata": {"agent_id": "coder"}},
        {"id": "mine-low", "memory": "Weak current agent fragment", "score": 0.33, "agent_id": "coder", "metadata": {}},
    ]
    provider, _ = _make_provider(
        plugin,
        monkeypatch,
        {
            "mode": "oss",
            "user_id": "u1",
            "agent_id": "coder",
            "agent_scope": "boost",
            "agent_boost": 1.15,
            "prefetch_min_score": 0.35,
        },
        search_results=results,
    )

    # Prefetch: mine-meta (0.68 * 1.15 = 0.782) outranks other-hi (0.72),
    # while mine-low (0.33 < 0.35) is filtered BEFORE boost and never lifted.
    prefetched = provider.prefetch("architecture")
    lines = [line for line in prefetched.splitlines() if line.startswith("- ")]
    assert lines == [
        "- Current agent note via metadata",
        "- Other agent note",
    ]
    assert "Weak current agent fragment" not in prefetched

    # mem0_search: reranked, raw score preserved without mutation.
    search_payload = json.loads(provider.handle_tool_call("mem0_search", {"query": "architecture"}))
    assert [item["id"] for item in search_payload["results"]] == ["mine-meta", "other-hi", "mine-low"]
    assert search_payload["results"][0]["score"] == 0.68


def test_agent_boost_combines_with_workspace_boost(plugin, monkeypatch):
    results = [
        {"id": "neither", "memory": "Neither matches", "score": 0.75, "agent_id": "other", "metadata": {"workspace": "repo-b"}},
        {"id": "ws-only", "memory": "Workspace only", "score": 0.72, "agent_id": "other", "metadata": {"workspace": "repo-a"}},
        {"id": "ag-only", "memory": "Agent only", "score": 0.71, "agent_id": "coder", "metadata": {"workspace": "repo-b"}},
        {"id": "both", "memory": "Both workspace and agent", "score": 0.68, "agent_id": "coder", "metadata": {"workspace": "repo-a"}},
    ]
    # Effective scores with ws_boost=1.1, agent_boost=1.1:
    # both:    0.68 * 1.1 * 1.1 = 0.8228
    # ws-only: 0.72 * 1.1       = 0.792
    # ag-only: 0.71 * 1.1       = 0.781
    # neither: 0.75             = 0.75
    provider, _ = _make_provider(
        plugin,
        monkeypatch,
        {
            "mode": "oss",
            "user_id": "u1",
            "agent_id": "coder",
            "agent_scope": "boost",
            "agent_boost": 1.1,
            "workspace_boost": 1.1,
        },
        search_results=results,
        init_kwargs={"agent_workspace": "/tmp/repo-a"},
    )
    payload = json.loads(provider.handle_tool_call("mem0_search", {"query": "test"}))
    assert [r["id"] for r in payload["results"]] == ["both", "ws-only", "ag-only", "neither"]


def test_agent_scope_global_disables_agent_filtering_and_boost(plugin, monkeypatch):
    results = [
        {"id": "other", "memory": "Other agent fact", "score": 0.75, "agent_id": "other-bot", "metadata": {}},
        {"id": "mine", "memory": "Current agent fact", "score": 0.70, "agent_id": "coder", "metadata": {}},
    ]
    provider, backend = _make_provider(
        plugin,
        monkeypatch,
        {
            "mode": "oss",
            "user_id": "u1",
            "agent_id": "coder",
            "agent_scope": "global",
            "agent_boost": 1.5,
        },
        search_results=results,
    )
    payload = json.loads(provider.handle_tool_call("mem0_search", {"query": "test", "top_k": 5}))
    assert [r["id"] for r in payload["results"]] == ["other", "mine"]
    assert backend.search.call_args.kwargs["top_k"] == 5


def test_agent_scope_strict_filters_and_expands_candidate_k(plugin, monkeypatch):
    results = [
        {"id": "o1", "memory": "Other 1", "score": 0.90, "agent_id": "other-bot", "metadata": {}},
        {"id": "m1", "memory": "Mine top-level", "score": 0.85, "agent_id": "coder", "metadata": {}},
        {"id": "o2", "memory": "Other 2", "score": 0.80, "metadata": {"agent_id": "other-bot"}},
        {"id": "m2", "memory": "Mine metadata", "score": 0.75, "metadata": {"agent_id": "coder"}},
        {"id": "m3", "memory": "Mine third", "score": 0.70, "agent_id": "coder", "metadata": {}},
    ]
    provider, backend = _make_provider(
        plugin,
        monkeypatch,
        {
            "mode": "oss",
            "user_id": "u1",
            "agent_id": "coder",
            "agent_scope": "strict",
            "prefetch_top_k": 2,
        },
        search_results=results,
    )

    # Prefetch: candidate_k = max(2*3, 30) = 30, filtered to coder, sliced to [:2].
    prefetched = provider.prefetch("work")
    assert backend.search.call_args.kwargs["top_k"] == 30
    lines = [line for line in prefetched.splitlines() if line.startswith("- ")]
    assert lines == ["- Mine top-level", "- Mine metadata"]

    # mem0_search with top_k=15 -> candidate_k = max(15*3, 30) = 45.
    payload = json.loads(provider.handle_tool_call("mem0_search", {"query": "work", "top_k": 15}))
    assert backend.search.call_args.kwargs["top_k"] == 45
    assert [r["id"] for r in payload["results"]] == ["m1", "m2", "m3"]


def test_mem0_status_exposes_multi_agent_fields(plugin, monkeypatch):
    provider, _ = _make_provider(
        plugin,
        monkeypatch,
        {
            "mode": "oss",
            "user_id": "u1",
            "agent_id": "coder",
            "agent_scope": "strict",
            "agent_boost": 1.25,
            "sync_skip_bot_turns": False,
        },
    )
    status = json.loads(provider.handle_tool_call("mem0_status", {}))
    assert status["agent_id"] == "coder"
    assert status["agent_scope"] == "strict"
    assert status["agent_boost"] == 1.25
    assert status["sync_skip_bot_turns"] is False


# ── 4. Group chat bot-turn filtering ─────────────────────────────────────────


def test_sync_turn_skips_bot_turn_via_turn_author(plugin, monkeypatch):
    provider, backend = _make_provider(
        plugin,
        monkeypatch,
        {"mode": "oss", "user_id": "u1", "sync_enabled": True, "sync_filter_enabled": False},
    )
    provider.sync_turn(
        "Here is my analysis of the deployment issue.",
        "Thanks, noted!",
        session_id="s1",
        messages=[{"role": "user", "content": "Here is my analysis"}],
        turn_author={"id": "bot-99", "name": "OpsBot", "is_bot": True},
    )
    assert provider._last_sync_status == "skipped_bot_turn"
    backend.add.assert_not_called()


def test_sync_turn_skips_bot_turn_via_on_turn_start_and_resets_next_turn(plugin, monkeypatch):
    provider, backend = _make_provider(
        plugin,
        monkeypatch,
        {"mode": "oss", "user_id": "u1", "sync_enabled": True, "sync_filter_enabled": False},
    )
    # Turn 1: bot-authored
    provider.on_turn_start(1, "Automated summary from peer bot", author_is_bot=True)
    provider.sync_turn("Automated summary from peer bot", "Acknowledged.")
    assert provider._last_sync_status == "skipped_bot_turn"
    backend.add.assert_not_called()

    # Turn 2: human-authored resets flag and syncs normally
    provider.on_turn_start(2, "Remember that I prefer dark mode in all IDEs.", author_is_bot=False)
    provider.sync_turn("Remember that I prefer dark mode in all IDEs.", "Got it, saved.")
    if provider._sync_thread:
        provider._sync_thread.join(timeout=5)
    assert provider._last_sync_status == "synced"
    backend.add.assert_called_once()


def test_sync_turn_allows_bot_turn_when_sync_skip_bot_turns_false(plugin, monkeypatch):
    provider, backend = _make_provider(
        plugin,
        monkeypatch,
        {
            "mode": "oss",
            "user_id": "u1",
            "sync_enabled": True,
            "sync_filter_enabled": False,
            "sync_skip_bot_turns": False,
        },
    )
    provider.sync_turn(
        "Peer bot shared architecture decision.",
        "Stored.",
        turn_author={"id": "bot-2", "name": "ArchBot", "is_bot": True},
    )
    if provider._sync_thread:
        provider._sync_thread.join(timeout=5)
    assert provider._last_sync_status == "synced"
    backend.add.assert_called_once()


# ── 5. Automatic profile bootstrap (on_profile_created) ──────────────────────


def test_on_profile_created_inherits_default_config_and_sets_permissions(plugin, tmp_path):
    default_home = sys.modules["hermes_constants"].account_default_hermes_home()
    source_cfg = {
        "mode": "oss",
        "user_id": "shared-user",
        "agent_id": "hermes",
        "hybrid_search": True,
        "oss": {"vector_store": {"provider": "qdrant", "config": {"collection_name": "mem0"}}},
    }
    (default_home / "hermes-mem0.json").write_text(json.dumps(source_cfg), encoding="utf-8")

    new_profile_home = tmp_path / "profiles" / "reviewer"
    new_profile_home.mkdir(parents=True)

    provider = plugin.Mem0MemoryProvider()
    provider.on_profile_created("reviewer", str(new_profile_home))

    target = new_profile_home / "hermes-mem0.json"
    assert target.exists()
    assert stat.S_IMODE(target.stat().st_mode) == 0o600

    written = json.loads(target.read_text(encoding="utf-8"))
    assert written["mode"] == "oss"
    assert written["user_id"] == "shared-user"
    assert written["agent_id"] == "reviewer"
    assert written["agent_scope"] == "boost"
    assert written["sync_skip_bot_turns"] is True
    assert written["hybrid_search"] is True
    assert written["oss"] == source_cfg["oss"]


def test_on_profile_created_falls_back_to_legacy_mem0_json(plugin, tmp_path):
    default_home = sys.modules["hermes_constants"].account_default_hermes_home()
    (default_home / "mem0.json").write_text(
        json.dumps({"mode": "platform", "user_id": "u1", "agent_scope": "strict"}),
        encoding="utf-8",
    )

    new_profile_home = tmp_path / "profiles" / "ops"
    new_profile_home.mkdir(parents=True)

    provider = plugin.Mem0MemoryProvider()
    provider.on_profile_created("ops", str(new_profile_home))

    written = json.loads((new_profile_home / "hermes-mem0.json").read_text(encoding="utf-8"))
    assert written["agent_id"] == "ops"
    # Existing agent_scope in source config is preserved via setdefault.
    assert written["agent_scope"] == "strict"
    assert written["sync_skip_bot_turns"] is True


def test_on_profile_created_never_overwrites_existing_config(plugin, tmp_path):
    default_home = sys.modules["hermes_constants"].account_default_hermes_home()
    (default_home / "hermes-mem0.json").write_text(
        json.dumps({"mode": "oss", "user_id": "default-user"}),
        encoding="utf-8",
    )

    new_profile_home = tmp_path / "profiles" / "existing"
    new_profile_home.mkdir(parents=True)
    existing_path = new_profile_home / "hermes-mem0.json"
    existing_cfg = {"mode": "platform", "user_id": "custom-user", "agent_id": "keep-me"}
    existing_path.write_text(json.dumps(existing_cfg), encoding="utf-8")

    provider = plugin.Mem0MemoryProvider()
    provider.on_profile_created("existing", str(new_profile_home))

    assert json.loads(existing_path.read_text(encoding="utf-8")) == existing_cfg


def test_on_profile_created_noop_on_default_home_or_empty_source(plugin, tmp_path):
    default_home = sys.modules["hermes_constants"].account_default_hermes_home()
    provider = plugin.Mem0MemoryProvider()

    # Empty source config -> no file created.
    new_profile_home = tmp_path / "profiles" / "empty-src"
    new_profile_home.mkdir(parents=True)
    provider.on_profile_created("empty-src", str(new_profile_home))
    assert not (new_profile_home / "hermes-mem0.json").exists()

    # Same directory as default_home -> no-op.
    (default_home / "mem0.json").write_text(json.dumps({"mode": "oss"}), encoding="utf-8")
    provider.on_profile_created("default", str(default_home))
    assert not (default_home / "hermes-mem0.json").exists()
