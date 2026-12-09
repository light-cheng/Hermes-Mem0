"""Unit tests for P1-4: recall_status, mem0_status, mem0_list, and backend list/health methods."""

from __future__ import annotations

import contextvars
from dataclasses import dataclass
import importlib
import importlib.util
import json
import sys
import threading
import time
import types
from pathlib import Path
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class _StubRecallStatus:
    provider_label: str
    count: int
    glyph: str = "🧠"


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
            "RecallStatus": _StubRecallStatus,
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

    spec = importlib.util.spec_from_file_location("test_obs_mem0", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.atexit, "register", lambda *args: None)
    yield module
    for name in list(sys.modules):
        if name.startswith("test_obs_mem0."):
            monkeypatch.delitem(sys.modules, name)


def _make_provider(plugin, monkeypatch, cfg: dict, backend=None, **init_kwargs):
    monkeypatch.setattr(plugin, "_load_config", lambda: dict(cfg))
    provider = plugin.Mem0MemoryProvider()
    if backend is None:
        backend = Mock()
        backend.search.return_value = []
        backend.list_memories.return_value = {"results": [], "total": 0}
        backend.health_stats.return_value = {
            "backend_ok": True,
            "collection": "mem0_test",
            "total_memories": 42,
            "error": None,
        }
    monkeypatch.setattr(provider, "_create_backend", lambda: backend)
    provider.initialize("test-session", **init_kwargs)
    return provider, backend


def test_tool_schemas_and_prompt_include_observability_tools(plugin, monkeypatch):
    provider, _ = _make_provider(plugin, monkeypatch, {"mode": "oss", "user_id": "test-u"})
    try:
        names = {s["name"] for s in provider.get_tool_schemas()}
        assert "mem0_status" in names
        assert "mem0_list" in names

        status_schema = next(s for s in provider.get_tool_schemas() if s["name"] == "mem0_status")
        assert status_schema["parameters"]["required"] == []

        list_schema = next(s for s in provider.get_tool_schemas() if s["name"] == "mem0_list")
        assert list_schema["parameters"]["required"] == []
        assert set(list_schema["parameters"]["properties"]) == {"limit", "offset"}

        prompt = provider.system_prompt_block()
        assert "mem0_status" in prompt
        assert "mem0_list" in prompt
    finally:
        provider.shutdown()


def test_recall_status_hit_and_clear_no_stale_count(plugin, monkeypatch):
    provider, backend = _make_provider(plugin, monkeypatch, {"prefetch_min_score": 0.35})
    try:
        # Initially None
        assert provider.recall_status() is None

        # Turn 1: 3 memories hit
        backend.search.return_value = [
            {"memory": "Prefers uv", "score": 0.9},
            {"memory": "Uses macOS", "score": 0.8},
            {"memory": "Likes concise answers", "score": 0.7},
            {"memory": "Below threshold", "score": 0.1},
        ]
        body = provider.prefetch("my python setup")
        assert body
        status = provider.recall_status()
        assert status == _StubRecallStatus(provider_label="Mem0", count=3)
        assert provider._last_recall_ts is not None

        # Turn 2: all results below threshold -> immediately clears to None
        backend.search.return_value = [{"memory": "Unrelated", "score": 0.1}]
        assert provider.prefetch("unrelated question") == ""
        assert provider.recall_status() is None

        # Turn 3: hits again (1 item), then Turn 4 skips via remaining_tokens -> clears to None
        backend.search.return_value = [{"memory": "Uses Qdrant", "score": 0.88}]
        assert provider.prefetch("vector store")
        assert provider.recall_status() == _StubRecallStatus(provider_label="Mem0", count=1)

        provider.on_turn_start(4, "tight budget query", remaining_tokens=500)
        assert provider.prefetch("tight budget query") == ""
        assert provider.recall_status() is None

        # Turn 5: hits again, then Turn 6 has breaker open -> clears to None
        assert provider.prefetch("vector store again")
        assert provider.recall_status() == _StubRecallStatus(provider_label="Mem0", count=1)

        provider._consecutive_failures = plugin._BREAKER_THRESHOLD
        provider._breaker_open_until = time.monotonic() + 60
        assert provider.prefetch("while breaker open") == ""
        assert provider.recall_status() is None

        # Turn 7: empty query also clears stale count
        provider._consecutive_failures = 0
        assert provider.prefetch("vector store 3")
        assert provider.recall_status() == _StubRecallStatus(provider_label="Mem0", count=1)
        assert provider.prefetch("") == ""
        assert provider.recall_status() is None
    finally:
        provider.shutdown()


def test_mem0_status_healthy_oss(plugin, monkeypatch):
    cfg = {
        "mode": "oss",
        "user_id": "test-user",
        "agent_id": "hermes",
        "sync_enabled": False,
        "pre_compress_enabled": True,
        "oss": {"vector_store": {"provider": "qdrant", "config": {"collection_name": "mem0_test"}}},
    }
    provider, backend = _make_provider(plugin, monkeypatch, cfg, agent_context="primary")
    try:
        backend.search.return_value = [{"memory": "Fact A", "score": 0.9}]
        provider.prefetch("fact")
        provider.sync_turn("hello", "world")

        data = json.loads(provider.handle_tool_call("mem0_status", {}))
        assert data["mode"] == "oss"
        assert data["user_id"] == "test-user"
        assert data["agent_id"] == "hermes"
        assert data["agent_context"] == "primary"
        assert data["backend_ok"] is True
        assert data["collection"] == "mem0_test"
        assert data["total_memories"] == 42
        assert data["breaker"] == {"state": "closed", "consecutive_failures": 0, "cooldown_remaining_secs": 0}
        assert data["sync_enabled"] is False
        assert data["pre_compress_enabled"] is True
        assert data["last_recall"]["count"] == 1
        assert data["last_recall"]["timestamp"] is not None
        assert data["last_sync"]["status"] == "skipped_disabled"
        assert data["last_sync"]["timestamp"] is not None
        assert "error" not in data
    finally:
        provider.shutdown()


def test_mem0_status_works_when_breaker_open_and_never_trips_breaker(plugin, monkeypatch):
    provider, backend = _make_provider(plugin, monkeypatch, {"mode": "platform", "api_key": "m0-super-secret-token-123"})
    try:
        provider._consecutive_failures = plugin._BREAKER_THRESHOLD
        provider._breaker_open_until = time.monotonic() + 90
        backend.health_stats.side_effect = RuntimeError("Connection refused with api_key=m0-super-secret-token-123")

        raw = provider.handle_tool_call("mem0_status", {})
        data = json.loads(raw)
        assert data["backend_ok"] is False
        assert data["breaker"]["state"] == "open"
        assert data["breaker"]["consecutive_failures"] == plugin._BREAKER_THRESHOLD
        assert data["breaker"]["cooldown_remaining_secs"] > 0
        assert "error" in data
        assert "m0-super-secret-token-123" not in raw
        # Calling mem0_status must never increment consecutive_failures
        assert provider._consecutive_failures == plugin._BREAKER_THRESHOLD
    finally:
        provider.shutdown()


def test_mem0_status_works_when_backend_none_and_redacts_secrets(plugin, monkeypatch):
    cfg = {
        "mode": "oss",
        "api_key": "sk-topsecret-999999",
        "oss": {
            "vector_store": {
                "provider": "qdrant",
                "config": {"collection_name": "mem0_test", "api_key": "qdrant-secret-key"},
            },
            "llm": {"provider": "openai", "config": {"api_key": "sk-llm-secret-123456"}},
        },
    }
    monkeypatch.setattr(plugin, "_load_config", lambda: dict(cfg))
    provider = plugin.Mem0MemoryProvider()
    monkeypatch.setattr(provider, "_create_backend", lambda: None)
    provider.initialize("test-session")
    provider._init_error = (
        "Failed connecting to https://admin:dbpass@qdrant.local:6333 "
        "with Bearer sk-llm-secret-123456 and qdrant-secret-key"
    )
    try:
        raw = provider.handle_tool_call("mem0_status", {})
        data = json.loads(raw)
        assert data["backend_ok"] is False
        assert data["collection"] == "mem0_test"
        assert data["total_memories"] is None
        assert "error" in data
        for secret in ("sk-topsecret-999999", "qdrant-secret-key", "sk-llm-secret-123456", "admin:dbpass"):
            assert secret not in raw
    finally:
        provider.shutdown()


def test_mem0_list_pagination_and_validation(plugin, monkeypatch):
    provider, backend = _make_provider(plugin, monkeypatch, {"user_id": "test-user"})
    backend.list_memories.return_value = {
        "results": [
            {
                "id": "m-1",
                "memory": "Prefers pytest",
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-02T00:00:00Z",
                "metadata": {"channel": "cli"},
            },
            {
                "id": "m-2",
                "memory": "Uses zsh",
                "created_at": "2026-01-03T00:00:00Z",
                "updated_at": None,
                "metadata": None,
            },
        ],
        "total": 15,
    }
    try:
        # Normal pagination
        data = json.loads(provider.handle_tool_call("mem0_list", {"limit": 10, "offset": 5}))
        backend.list_memories.assert_called_with(user_id="test-user", limit=10, offset=5)
        assert data["count"] == 2
        assert data["offset"] == 5
        assert data["total"] == 15
        assert data["results"][0] == {
            "id": "m-1",
            "memory": "Prefers pytest",
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-02T00:00:00Z",
            "metadata": {"channel": "cli"},
        }
        assert data["results"][1]["metadata"] == {}

        # Clamping limit > 100 and < 1
        provider.handle_tool_call("mem0_list", {"limit": 500})
        assert backend.list_memories.call_args.kwargs == {"user_id": "test-user", "limit": 100, "offset": 0}
        provider.handle_tool_call("mem0_list", {"limit": 0})
        assert backend.list_memories.call_args.kwargs == {"user_id": "test-user", "limit": 1, "offset": 0}

        # Bad arguments never hit backend or trip breaker
        backend.list_memories.reset_mock()
        for bad_args in (
            {"limit": "abc"},
            {"limit": True},
            {"limit": 2.5},
            {"offset": "xyz"},
            {"offset": False},
            {"offset": -1},
        ):
            res = json.loads(provider.handle_tool_call("mem0_list", bad_args))
            assert "error" in res
        backend.list_memories.assert_not_called()
        assert provider._consecutive_failures == 0
    finally:
        provider.shutdown()


def test_oss_backend_list_memories_and_health_stats(plugin):
    backend_mod = importlib.import_module(f"{plugin.__name__}._backend")
    oss = object.__new__(backend_mod.OSSBackend)
    oss._lock = backend_mod.nullcontext()
    oss._closed = False
    oss._collection_name = "mem0_test"
    oss._secrets = ("secret-oss-key",)

    qdrant_client = Mock()
    qdrant_client.count.return_value = types.SimpleNamespace(count=25)
    memory = Mock()
    memory.vector_store = types.SimpleNamespace(client=qdrant_client, collection_name="mem0_test")
    oss._memory = memory

    # Fewer results than limit + offset -> total is len(all_results)
    memory.get_all.return_value = {"results": [{"id": f"id-{i}", "memory": f"m{i}"} for i in range(4)]}
    res = oss.list_memories(user_id="u1", limit=5, offset=1)
    assert [r["id"] for r in res["results"]] == ["id-1", "id-2", "id-3"]
    assert res["total"] == 4

    # Full page -> falls back to Qdrant count
    memory.get_all.return_value = {"results": [{"id": f"id-{i}", "memory": f"m{i}"} for i in range(3)]}
    res = oss.list_memories(user_id="u1", limit=2, offset=1)
    assert [r["id"] for r in res["results"]] == ["id-1", "id-2"]
    assert res["total"] == 25

    # health_stats happy path
    stats = oss.health_stats(user_id="u1")
    assert stats == {"backend_ok": True, "collection": "mem0_test", "total_memories": 25, "error": None}

    # health_stats error redacts secret
    qdrant_client.count.side_effect = RuntimeError("Auth failed for secret-oss-key at http://u:p@qdrant:6333")
    stats = oss.health_stats(user_id="u1")
    assert stats["backend_ok"] is False
    assert stats["collection"] == "mem0_test"
    assert stats["total_memories"] is None
    assert "secret-oss-key" not in stats["error"]
    assert "u:p@" not in stats["error"]


def test_selfhosted_backend_list_memories_and_health_stats(plugin):
    import httpx

    backend_mod = importlib.import_module(f"{plugin.__name__}._backend")
    requests = []

    def respond(request):
        requests.append(request)
        if request.url.params.get("user_id") == "broken":
            return httpx.Response(500, text="Server error with X-API-Key: sh-secret-key")
        return httpx.Response(
            200,
            json={"results": [{"id": f"m{i}", "memory": f"fact {i}"} for i in range(5)]},
        )

    client = backend_mod.SelfHostedBackend(
        "sh-secret-key",
        "http://localhost:8888",
        transport=httpx.MockTransport(respond),
    )
    try:
        res = client.list_memories(user_id="u1", limit=2, offset=2)
        assert [r["id"] for r in res["results"]] == ["m2", "m3"]
        assert res["total"] == 5
        assert requests[-1].method == "GET"
        assert requests[-1].url.path == "/memories"
        assert requests[-1].url.params["user_id"] == "u1"

        ok_stats = client.health_stats(user_id="u1")
        assert ok_stats == {"backend_ok": True, "collection": None, "total_memories": 5, "error": None}

        err_stats = client.health_stats(user_id="broken")
        assert err_stats["backend_ok"] is False
        assert err_stats["total_memories"] is None
        assert "sh-secret-key" not in (err_stats["error"] or "")
    finally:
        client.close()


def test_platform_backend_list_memories_and_health_stats(plugin, monkeypatch):
    backend_mod = importlib.import_module(f"{plugin.__name__}._backend")
    mock_client = Mock()
    mock_client.get_all.return_value = {
        "results": [{"id": f"p{i}", "memory": f"pfact {i}"} for i in range(4)]
    }
    monkeypatch.setitem(sys.modules, "mem0", types.SimpleNamespace(MemoryClient=Mock(return_value=mock_client)))

    pb = backend_mod.PlatformBackend("m0-platform-secret-999")
    res = pb.list_memories(user_id="u-plat", limit=2, offset=1)
    mock_client.get_all.assert_called_with(filters={"user_id": "u-plat"})
    assert [r["id"] for r in res["results"]] == ["p1", "p2"]
    assert res["total"] == 4

    stats = pb.health_stats(user_id="u-plat")
    assert stats == {"backend_ok": True, "collection": None, "total_memories": 4, "error": None}

    mock_client.get_all.side_effect = RuntimeError("401 Unauthorized Token m0-platform-secret-999")
    err_stats = pb.health_stats(user_id="u-plat")
    assert err_stats["backend_ok"] is False
    assert "m0-platform-secret-999" not in (err_stats["error"] or "")


@dataclass(frozen=True)
class _StubAgentNotice:
    text: str
    level: str = "info"
    kind: str = "sticky"
    ttl_ms: int | None = None
    key: str | None = None
    id: str | None = None


def test_notice_callback_fires_once_per_trip_and_resets_on_recovery(plugin, monkeypatch):
    credits_mod = types.ModuleType("agent.credits_tracker")
    credits_mod.AgentNotice = _StubAgentNotice
    monkeypatch.setitem(sys.modules, "agent.credits_tracker", credits_mod)

    notices: list[_StubAgentNotice] = []
    provider, _ = _make_provider(
        plugin,
        monkeypatch,
        {"mode": "oss", "user_id": "test-u"},
        notice_callback=notices.append,
    )
    try:
        # Below threshold: no notice
        for _ in range(plugin._BREAKER_THRESHOLD - 1):
            provider._record_failure()
        assert notices == []

        # Hitting threshold: fires exactly once with expected AgentNotice fields
        provider._record_failure()
        assert len(notices) == 1
        assert notices[0].level == "warn"
        assert notices[0].kind == "sticky"
        assert notices[0].key == "hermes-mem0:breaker-open"
        assert notices[0].id == "hermes-mem0:breaker-open"
        assert "circuit breaker open" in notices[0].text.lower()

        # Additional failures while already open do NOT emit duplicate notices
        for _ in range(3):
            provider._record_failure()
        assert len(notices) == 1

        # Recovery resets state; subsequent trip emits a fresh notice
        provider._record_success()
        assert provider._breaker_notice_sent is False
        for _ in range(plugin._BREAKER_THRESHOLD):
            provider._record_failure()
        assert len(notices) == 2
        assert notices[1].key == "hermes-mem0:breaker-open"
    finally:
        provider.shutdown()


def test_notice_callback_errors_and_missing_api_safely_noop(plugin, monkeypatch):
    credits_mod = types.ModuleType("agent.credits_tracker")
    credits_mod.AgentNotice = _StubAgentNotice
    monkeypatch.setitem(sys.modules, "agent.credits_tracker", credits_mod)

    # 1. Callback raising an exception must never crash _record_failure
    def exploding_cb(_notice):
        raise RuntimeError("notice UI failure")

    provider, _ = _make_provider(
        plugin,
        monkeypatch,
        {"mode": "platform"},
        notice_callback=exploding_cb,
    )
    try:
        for _ in range(plugin._BREAKER_THRESHOLD):
            provider._record_failure()
        assert provider._is_breaker_open() is True
    finally:
        provider.shutdown()

    # 2. Missing notice_callback cleanly no-ops
    provider_no_cb, _ = _make_provider(plugin, monkeypatch, {"mode": "platform"})
    try:
        assert provider_no_cb._notice_callback is None
        for _ in range(plugin._BREAKER_THRESHOLD):
            provider_no_cb._record_failure()
        assert provider_no_cb._is_breaker_open() is True
    finally:
        provider_no_cb.shutdown()

    # 3. Missing AgentNotice (older Hermes) cleanly no-ops even when callback is provided
    empty_credits = types.ModuleType("agent.credits_tracker")
    monkeypatch.setitem(sys.modules, "agent.credits_tracker", empty_credits)
    called = []
    provider_old_hermes, _ = _make_provider(
        plugin,
        monkeypatch,
        {"mode": "platform"},
        notice_callback=called.append,
    )
    try:
        for _ in range(plugin._BREAKER_THRESHOLD):
            provider_old_hermes._record_failure()
        assert provider_old_hermes._is_breaker_open() is True
        assert called == []
    finally:
        provider_old_hermes.shutdown()
