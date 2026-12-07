"""Unit tests for P0-2: prefetch score filtering, token budgeting, and remaining_tokens."""

from __future__ import annotations

import contextvars
import importlib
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

    spec = importlib.util.spec_from_file_location("test_prefetch_mem0", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.atexit, "register", lambda *args: None)
    yield module
    for name in list(sys.modules):
        if name.startswith("test_prefetch_mem0."):
            monkeypatch.delitem(sys.modules, name)


def _make_provider(plugin, monkeypatch, cfg: dict, search_results: list):
    monkeypatch.setattr(plugin, "_load_config", lambda: dict(cfg))
    provider = plugin.Mem0MemoryProvider()
    backend = Mock()
    backend.search.return_value = search_results
    monkeypatch.setattr(provider, "_create_backend", lambda: backend)
    provider.initialize("test-session")
    return provider, backend


def test_prefetch_filters_below_min_score_and_sorts_descending(plugin, monkeypatch):
    results = [
        {"memory": "Low relevance fact", "score": 0.20},
        {"memory": "Medium relevance fact", "score": 0.55},
        {"memory": "High relevance fact", "score": 0.91},
        {"memory": "Borderline dropped", "score": 0.34},
    ]
    provider, backend = _make_provider(plugin, monkeypatch, {"prefetch_min_score": 0.35}, results)
    try:
        body = provider.prefetch("what do I prefer?")
        assert "Low relevance fact" not in body
        assert "Borderline dropped" not in body
        assert "High relevance fact" in body
        assert "Medium relevance fact" in body
        assert body.index("High relevance fact") < body.index("Medium relevance fact")
        assert provider._last_recall_count == 2
    finally:
        provider.shutdown()


def test_prefetch_returns_empty_when_all_below_threshold(plugin, monkeypatch):
    results = [
        {"memory": "Irrelevant A", "score": 0.12},
        {"memory": "Irrelevant B", "score": 0.30},
    ]
    provider, _ = _make_provider(plugin, monkeypatch, {"prefetch_min_score": 0.35}, results)
    try:
        assert provider.prefetch("completely unrelated query") == ""
        assert provider._last_recall_count == 0
    finally:
        provider.shutdown()


def test_prefetch_keeps_items_without_score_field(plugin, monkeypatch):
    results = [
        {"memory": "Fact without score"},
        {"memory": "Another unscored fact", "score": None},
    ]
    provider, _ = _make_provider(plugin, monkeypatch, {"prefetch_min_score": 0.8}, results)
    try:
        body = provider.prefetch("unscored test")
        assert "Fact without score" in body
        assert "Another unscored fact" in body
        assert provider._last_recall_count == 2
    finally:
        provider.shutdown()


def test_prefetch_respects_token_budget_strictly(plugin, monkeypatch):
    filters = importlib.import_module(f"{plugin.__name__}._filters")
    long_results = [
        {"memory": f"记忆条目{i}：" + ("这是用于测试预算截断的长文本内容。" * 25), "score": 0.95 - i * 0.02}
        for i in range(10)
    ]
    provider, _ = _make_provider(plugin, monkeypatch, {"prefetch_max_tokens": 500}, long_results)
    try:
        body = provider.prefetch("tell me my long memories")
        assert body.startswith("## Mem0 Memory\n")
        assert filters.estimate_tokens(body) <= 500
        assert provider._last_recall_count >= 1
        assert provider._last_recall_count < 10
    finally:
        provider.shutdown()


def test_prefetch_remaining_tokens_skip_and_low_context_halving(plugin, monkeypatch):
    filters = importlib.import_module(f"{plugin.__name__}._filters")
    long_results = [
        {"memory": f"Item {i}: " + ("Detailed engineering preference description. " * 20), "score": 0.9 - i * 0.02}
        for i in range(10)
    ]
    cfg = {
        "prefetch_max_tokens": 1800,
        "prefetch_low_context_tokens": 4000,
        "prefetch_skip_tokens": 1500,
    }
    provider, backend = _make_provider(plugin, monkeypatch, cfg, long_results)
    try:
        # 1. remaining_tokens < skip threshold -> skip completely, 0 backend calls
        provider.on_turn_start(1, "low budget query", remaining_tokens=1000)
        assert provider.prefetch("low budget query") == ""
        backend.search.assert_not_called()
        assert provider._last_recall_count == 0

        # 2. remaining_tokens in [1500, 4000) -> budget reduced to max(200, min(900, 3000//4=750)) = 750
        provider.on_turn_start(2, "medium budget query", remaining_tokens=3000)
        body_mid = provider.prefetch("medium budget query")
        assert backend.search.call_count == 1
        assert filters.estimate_tokens(body_mid) <= 750

        # 3. Next turn without remaining_tokens restores full budget (no stale value carried over)
        provider.on_turn_start(3, "full budget query")
        body_full = provider.prefetch("full budget query")
        assert backend.search.call_count == 2
        assert filters.estimate_tokens(body_full) > 750
        assert filters.estimate_tokens(body_full) <= 1800
    finally:
        provider.shutdown()


def test_prefetch_top_k_and_config_clamping(plugin, monkeypatch):
    provider, backend = _make_provider(
        plugin,
        monkeypatch,
        {"prefetch_top_k": 999, "prefetch_min_score": -0.5},
        [{"memory": "A", "score": 0.1}],
    )
    try:
        assert provider._prefetch_top_k == 50
        assert provider._prefetch_min_score == 0.0
        provider.prefetch("check top_k")
        assert backend.search.call_args.kwargs["top_k"] == 50
    finally:
        provider.shutdown()
