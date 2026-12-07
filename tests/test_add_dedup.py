"""Unit tests for P1-6: mem0_add pre-write similarity dedup and optional infer/force."""

from __future__ import annotations

import contextvars
import importlib.util
import json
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

    spec = importlib.util.spec_from_file_location("test_dedup_mem0", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.atexit, "register", lambda *args: None)
    yield module
    for name in list(sys.modules):
        if name.startswith("test_dedup_mem0."):
            monkeypatch.delitem(sys.modules, name)


def _make_provider(plugin, monkeypatch, cfg: dict | None = None):
    monkeypatch.setattr(plugin, "_load_config", lambda: dict(cfg or {"mode": "oss"}))
    provider = plugin.Mem0MemoryProvider()
    backend = Mock()
    backend.search.return_value = []
    backend.add.return_value = {"event_id": "evt-1"}
    monkeypatch.setattr(provider, "_create_backend", lambda: backend)
    provider.initialize("test-session")
    return provider, backend


def test_mem0_add_schema_exposes_infer_and_force(plugin, monkeypatch):
    provider, _ = _make_provider(plugin, monkeypatch)
    try:
        add_schema = next(s for s in provider.get_tool_schemas() if s["name"] == "mem0_add")
        assert add_schema["parameters"]["required"] == ["content"]
        props = add_schema["parameters"]["properties"]
        assert props["infer"]["type"] == "boolean"
        assert props["force"]["type"] == "boolean"
    finally:
        provider.shutdown()


def test_mem0_add_skips_when_highly_similar_memory_exists(plugin, monkeypatch):
    provider, backend = _make_provider(plugin, monkeypatch, {"mode": "oss", "add_dedup_threshold": 0.92})
    backend.search.return_value = [
        {"id": "mem-low", "memory": "Unrelated fact", "score": 0.50},
        {"id": "mem-dup-1", "memory": "User prefers uv for Python", "score": 0.94},
        {"id": "mem-dup-2", "memory": "User uses uv", "score": 0.96},
    ]
    try:
        res = json.loads(provider.handle_tool_call("mem0_add", {"content": "User prefers uv for Python envs"}))
        assert res["skipped"] is True
        assert "mem0_update" in res["result"]
        assert "force=true" in res["result"]
        assert res["similar_memories"] == [
            {"id": "mem-dup-2", "memory": "User uses uv", "score": 0.96},
            {"id": "mem-dup-1", "memory": "User prefers uv for Python", "score": 0.94},
        ]
        backend.search.assert_called_once()
        assert backend.search.call_args.kwargs["top_k"] == 3
        assert backend.search.call_args.kwargs["rerank"] is False
        backend.add.assert_not_called()
        assert provider._turn_added_texts == []
    finally:
        provider.shutdown()


def test_mem0_add_stores_when_below_threshold(plugin, monkeypatch):
    provider, backend = _make_provider(plugin, monkeypatch, {"mode": "oss", "add_dedup_threshold": 0.92})
    backend.search.return_value = [
        {"id": "mem-1", "memory": "User uses Python", "score": 0.85},
    ]
    try:
        res = json.loads(provider.handle_tool_call("mem0_add", {"content": "User prefers uv over poetry"}))
        assert res.get("skipped") is not True
        assert res["result"] == "Fact stored."
        backend.add.assert_called_once()
        assert backend.add.call_args.kwargs["infer"] is False
        assert len(provider._turn_added_texts) == 1
    finally:
        provider.shutdown()


def test_mem0_add_force_bypasses_dedup_check(plugin, monkeypatch):
    provider, backend = _make_provider(plugin, monkeypatch, {"mode": "oss"})
    backend.search.return_value = [{"id": "mem-1", "memory": "Exact same", "score": 0.99}]
    try:
        res = json.loads(provider.handle_tool_call("mem0_add", {"content": "Exact same", "force": True}))
        assert res.get("skipped") is not True
        assert res["result"] == "Fact stored."
        backend.search.assert_not_called()
        backend.add.assert_called_once()
        assert backend.add.call_args.kwargs["infer"] is False
    finally:
        provider.shutdown()


def test_mem0_add_infer_bypasses_dedup_and_passes_infer_true(plugin, monkeypatch):
    provider, backend = _make_provider(plugin, monkeypatch, {"mode": "oss"})
    backend.search.return_value = [{"id": "mem-1", "memory": "Exact same", "score": 0.99}]
    try:
        res = json.loads(provider.handle_tool_call("mem0_add", {"content": "Extract this fact", "infer": True}))
        assert res.get("skipped") is not True
        assert res["result"] == "Fact stored."
        backend.search.assert_not_called()
        backend.add.assert_called_once()
        assert backend.add.call_args.kwargs["infer"] is True
    finally:
        provider.shutdown()


def test_mem0_add_dedup_threshold_zero_disables_precheck(plugin, monkeypatch):
    provider, backend = _make_provider(plugin, monkeypatch, {"mode": "oss", "add_dedup_threshold": 0})
    backend.search.return_value = [{"id": "mem-1", "memory": "Exact same", "score": 0.99}]
    try:
        res = json.loads(provider.handle_tool_call("mem0_add", {"content": "Exact same"}))
        assert res.get("skipped") is not True
        backend.search.assert_not_called()
        backend.add.assert_called_once()
    finally:
        provider.shutdown()


def test_mem0_add_precheck_search_exception_falls_back_to_add(plugin, monkeypatch):
    provider, backend = _make_provider(plugin, monkeypatch, {"mode": "oss", "add_dedup_threshold": 0.92})
    backend.search.side_effect = RuntimeError("transient search timeout")
    try:
        res = json.loads(provider.handle_tool_call("mem0_add", {"content": "Important user preference"}))
        assert res.get("skipped") is not True
        assert res["result"] == "Fact stored."
        backend.search.assert_called_once()
        backend.add.assert_called_once()
        assert provider._consecutive_failures == 0
    finally:
        provider.shutdown()
