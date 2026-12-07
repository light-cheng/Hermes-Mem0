"""Unit tests for P0-3: on_pre_compress v2 checkpoint protocol."""

from __future__ import annotations

import contextvars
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

    spec = importlib.util.spec_from_file_location("test_precompress_mem0", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.atexit, "register", lambda *args: None)
    yield module
    for name in list(sys.modules):
        if name.startswith("test_precompress_mem0."):
            monkeypatch.delitem(sys.modules, name)


def _make_provider(plugin, monkeypatch, cfg: dict, backend=None):
    monkeypatch.setattr(plugin, "_load_config", lambda: dict(cfg))
    provider = plugin.Mem0MemoryProvider()
    if backend is None:
        backend = Mock()
        backend.add.return_value = {"results": []}
    monkeypatch.setattr(provider, "_create_backend", lambda: backend)
    provider.initialize("test-session")
    return provider, backend


def test_checkpoint_api_version_is_v2(plugin):
    assert plugin.Mem0MemoryProvider.pre_compress_checkpoint_api_version == 2


def test_clean_pre_compress_messages_filters_and_trims(plugin):
    filters = importlib.import_module(f"{plugin.__name__}._filters")

    messages = [
        {"role": "system", "content": "System prompt should be dropped"},
        {"role": "tool", "content": "Tool output should be dropped"},
        {"role": "user", "content": "好的！"},
        {"role": "user", "content": "ok"},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                {"type": "text", "text": "<memory-context>old</memory-context>我决定了新服务统一使用 FastAPI。"},
            ],
        },
        {"role": "assistant", "content": "收到，我会在方案中采用 FastAPI。"},
    ]
    cleaned = filters.clean_pre_compress_messages(messages, max_messages=40, max_chars=12000)
    assert cleaned == [
        {"role": "user", "content": "我决定了新服务统一使用 FastAPI。"},
        {"role": "assistant", "content": "收到，我会在方案中采用 FastAPI。"},
    ]

    # Respects max_messages and max_chars from the end in chronological order
    many = [{"role": "user", "content": f"重要决策编号 {i}：使用独立 Qdrant 服务"} for i in range(10)]
    trimmed_count = filters.clean_pre_compress_messages(many, max_messages=3, max_chars=12000)
    assert len(trimmed_count) == 3
    assert trimmed_count[0]["content"].startswith("重要决策编号 7")
    assert trimmed_count[-1]["content"].startswith("重要决策编号 9")

    trimmed_chars = filters.clean_pre_compress_messages(many, max_messages=10, max_chars=45)
    assert sum(len(m["content"]) for m in trimmed_chars) <= 45
    assert trimmed_chars[-1]["content"].startswith("重要决策编号 9")


def test_pre_compress_runs_when_sync_disabled_and_is_non_blocking(plugin, monkeypatch):
    started = threading.Event()
    release = threading.Event()

    backend = Mock()

    def slow_add(*args, **kwargs):
        started.set()
        release.wait(timeout=2.0)
        return {"results": []}

    backend.add.side_effect = slow_add
    cfg = {"sync_enabled": False, "pre_compress_enabled": True}
    provider, backend = _make_provider(plugin, monkeypatch, cfg, backend=backend)
    try:
        msgs = [
            {"role": "user", "content": "我们团队约定每周三下午三点做代码评审。"},
            {"role": "assistant", "content": "好的，已记录评审时间。"},
        ]
        t0 = time.monotonic()
        ret = provider.on_pre_compress(msgs, require_checkpoint=False)
        elapsed_ms = (time.monotonic() - t0) * 1000
        assert ret == ""
        assert elapsed_ms < 50, f"Expected non-blocking (<50ms), got {elapsed_ms:.1f}ms"
        assert started.wait(timeout=2.0)
        release.set()
        provider.shutdown()
        backend.add.assert_called_once()
        assert backend.add.call_args.kwargs["infer"] is True
        assert backend.add.call_args.kwargs["metadata"]["source"] == "pre_compress"
    finally:
        release.set()


def test_pre_compress_disabled_skips_in_non_checkpoint_mode(plugin, monkeypatch):
    cfg = {"pre_compress_enabled": False}
    provider, backend = _make_provider(plugin, monkeypatch, cfg)
    try:
        ret = provider.on_pre_compress(
            [{"role": "user", "content": "请记住我的默认编辑器是 Neovim。"}],
            require_checkpoint=False,
        )
        assert ret == ""
        backend.add.assert_not_called()
    finally:
        provider.shutdown()


def test_pre_compress_skips_empty_or_trivial_messages(plugin, monkeypatch):
    provider, backend = _make_provider(plugin, monkeypatch, {"pre_compress_enabled": True})
    try:
        assert provider.on_pre_compress([], require_checkpoint=False) == ""
        assert provider.on_pre_compress([{"role": "user", "content": "好的"}], require_checkpoint=False) == ""
        assert provider.on_pre_compress([{"role": "user", "content": "ok"}], require_checkpoint=True) == ""
        backend.add.assert_not_called()
    finally:
        provider.shutdown()


def test_pre_compress_require_checkpoint_fail_closed_on_missing_backend_or_open_breaker(plugin, monkeypatch):
    provider = plugin.Mem0MemoryProvider()
    provider._backend = None
    with pytest.raises(RuntimeError, match="not initialized"):
        provider.on_pre_compress(
            [{"role": "user", "content": "这是一条必须保存的重要决策。"}],
            require_checkpoint=True,
        )

    provider2, backend2 = _make_provider(plugin, monkeypatch, {"pre_compress_enabled": True})
    try:
        for _ in range(plugin._BREAKER_THRESHOLD):
            provider2._record_failure()
        with pytest.raises(RuntimeError, match="circuit breaker"):
            provider2.on_pre_compress(
                [{"role": "user", "content": "这是一条必须保存的重要决策。"}],
                require_checkpoint=True,
            )
        backend2.add.assert_not_called()
    finally:
        provider2.shutdown()


def test_pre_compress_require_checkpoint_sync_and_propagates_errors(plugin, monkeypatch):
    provider, backend = _make_provider(plugin, monkeypatch, {"pre_compress_enabled": False})
    try:
        msgs = [{"role": "user", "content": "所有生产部署必须经过 staging 验证。"}]
        assert provider.on_pre_compress(msgs, require_checkpoint=True) == ""
        backend.add.assert_called_once()
        assert backend.add.call_args.kwargs["infer"] is True
        assert backend.add.call_args.kwargs["metadata"]["source"] == "pre_compress"

        backend.add.side_effect = ConnectionError("Qdrant unreachable")
        with pytest.raises(ConnectionError, match="Qdrant unreachable"):
            provider.on_pre_compress(msgs, require_checkpoint=True)
        assert provider._consecutive_failures == 1
    finally:
        provider.shutdown()
