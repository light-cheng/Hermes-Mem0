"""Unit tests for P0-1: sync_turn filtering, truncation, context isolation, and dedup."""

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

    spec = importlib.util.spec_from_file_location("test_sync_mem0", ROOT / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.atexit, "register", lambda *args: None)
    yield module
    for name in list(sys.modules):
        if name.startswith("test_sync_mem0."):
            monkeypatch.delitem(sys.modules, name)


def _make_provider(plugin, monkeypatch, cfg: dict, **init_kwargs):
    monkeypatch.setattr(plugin, "_load_config", lambda: dict(cfg))
    provider = plugin.Mem0MemoryProvider()
    backend = Mock()
    backend.add.return_value = {"results": []}
    backend.search.return_value = []
    monkeypatch.setattr(provider, "_create_backend", lambda: backend)
    provider.initialize("test-session", **init_kwargs)
    return provider, backend


def test_infer_default_sync_max_chars(plugin):
    filters = importlib.import_module(f"{plugin.__name__}._filters")

    for small_model in ("bge-small-zh-v1.5:f16", "BAAI/bge-base-en-v1.5", "all-MiniLM-L6-v2", "intfloat/e5-small-v2"):
        cfg = {"mode": "oss", "oss": {"embedder": {"config": {"model": small_model}}}}
        assert filters.infer_default_sync_max_chars(cfg) == 450

    for modern_model in ("bge-m3", "text-embedding-3-small", "jina-embeddings-v3", "nomic-embed-text", "qwen3-embedding"):
        cfg = {"mode": "oss", "oss": {"embedder": {"config": {"model": modern_model}}}}
        assert filters.infer_default_sync_max_chars(cfg) == 3000

    assert filters.infer_default_sync_max_chars({"mode": "platform"}) == 3000
    assert filters.infer_default_sync_max_chars({"mode": "self-hosted", "host": "http://localhost:8888"}) == 3000


def test_long_chinese_turn_not_truncated_to_450_for_bge_m3(plugin, monkeypatch):
    cfg = {
        "mode": "oss",
        "sync_enabled": True,
        "oss": {"embedder": {"config": {"model": "bge-m3"}}},
    }
    provider, backend = _make_provider(plugin, monkeypatch, cfg)
    try:
        assert provider._sync_max_chars == 3000
        long_user = "我平时开发项目非常喜欢使用 uv 管理 Python 虚拟环境，并且偏好清晰的模块化结构。" * 40
        assert len(long_user) > 1500
        provider.sync_turn(long_user, "明白，我会记住你的开发偏好。")
        if provider._sync_thread:
            provider._sync_thread.join(timeout=5)
        backend.add.assert_called_once()
        sent_user = backend.add.call_args.args[0][0]["content"]
        assert len(sent_user) > 1200
        assert len(sent_user) <= 3000
        assert provider._last_sync_status == "synced"
    finally:
        provider.shutdown()


def test_explicit_sync_max_chars_zero_means_unlimited(plugin, monkeypatch):
    cfg = {
        "mode": "oss",
        "sync_enabled": True,
        "sync_max_chars": 0,
        "oss": {"embedder": {"config": {"model": "bge-small-zh-v1.5"}}},
    }
    provider, backend = _make_provider(plugin, monkeypatch, cfg)
    try:
        assert provider._sync_max_chars == 0
        long_user = "这是一段超过三千字的长期偏好说明，希望能够完整保留不要被截断。" * 120
        provider.sync_turn(long_user, "已记录。")
        if provider._sync_thread:
            provider._sync_thread.join(timeout=5)
        sent_user = backend.add.call_args.args[0][0]["content"]
        assert len(sent_user) == len(long_user)
    finally:
        provider.shutdown()


@pytest.mark.parametrize("ctx", ["cron", "subagent", "flush"])
def test_agent_context_blocks_non_primary_sync(plugin, monkeypatch, ctx):
    provider, backend = _make_provider(plugin, monkeypatch, {"sync_enabled": True}, agent_context=ctx)
    try:
        provider.sync_turn("我以后都想用 Rust 写命令行工具，不要再推荐 Bash 脚本了。", "好的，已记住。")
        backend.add.assert_not_called()
        assert provider._last_sync_status == f"skipped_context:{ctx}"
    finally:
        provider.shutdown()


def test_agent_context_allows_configured_whitelist(plugin, monkeypatch):
    cfg = {"sync_enabled": True, "sync_allowed_contexts": ["primary", "subagent"]}
    provider, backend = _make_provider(plugin, monkeypatch, cfg, agent_context="subagent")
    try:
        provider.sync_turn("我以后都想用 Rust 写命令行工具，不要再推荐 Bash 脚本了。", "好的，已记住。")
        if provider._sync_thread:
            provider._sync_thread.join(timeout=5)
        backend.add.assert_called_once()
    finally:
        provider.shutdown()


def test_should_sync_turn_filters_noise(plugin):
    filters = importlib.import_module(f"{plugin.__name__}._filters")

    # Trivial prompts
    for msg in ("", "   ", "ok", "thanks!", "/help", "Yes."):
        ok, reason = filters.should_sync_turn(msg, "Sure.")
        assert not ok and reason == "trivial_prompt", (msg, ok, reason)

    # Chinese acks / greetings
    for msg in ("好的", "好的！", "收到。", "明白", "行", "嗯嗯", "可以", "谢谢~", "感谢", "继续", "没问题！", "了解", "知道了", "好哒", "辛苦了"):
        ok, reason = filters.should_sync_turn(msg, "不客气。")
        assert not ok and reason == "trivial_ack_zh", (msg, ok, reason)

    # Too short without digits/proper nouns
    for msg in ("测试一下", "啊这", "why?"):
        ok, reason = filters.should_sync_turn(msg, "reply")
        assert not ok and reason == "too_short", (msg, ok, reason)

    # Short WITH digit or proper acronym is allowed
    assert filters.should_sync_turn("端口8080", "ok")[0] is True
    assert filters.should_sync_turn("我用UV", "ok")[0] is True

    # Pure fenced code / traceback / command
    code_only = "看下：\n```python\nraise ValueError('boom')\n```"
    ok, reason = filters.should_sync_turn(code_only, "fixed")
    assert not ok and reason == "code_or_log_only"

    traceback_only = (
        "Traceback (most recent call last):\n"
        '  File "app.py", line 42, in main\n'
        "ValueError: invalid literal"
    )
    ok, reason = filters.should_sync_turn(traceback_only, "fixed")
    assert not ok and reason == "code_or_log_only"

    # Code with sufficient natural language explanation is allowed
    with_explanation = "我在这个项目里统一要求用 pytest 跑异步测试，下面是我常用的配置模板：\n```toml\n[tool.pytest.ini_options]\n```"
    assert filters.should_sync_turn(with_explanation, "记住了") == (True, "ok")


def test_sync_turn_strips_memory_context(plugin, monkeypatch):
    provider, backend = _make_provider(plugin, monkeypatch, {"sync_enabled": True})
    try:
        user_msg = "<memory-context>\n## Mem0 Memory\n- Old fact\n</memory-context>\n我最近搬到上海工作了，平时主要用 MacBook。"
        asst_msg = "<memory-context>echo</memory-context>好的，记住了你在上海工作。"
        provider.sync_turn(user_msg, asst_msg)
        if provider._sync_thread:
            provider._sync_thread.join(timeout=5)
        backend.add.assert_called_once()
        sent = backend.add.call_args.args[0]
        assert "<memory-context>" not in sent[0]["content"]
        assert "上海" in sent[0]["content"]
        assert "<memory-context>" not in sent[1]["content"]
    finally:
        provider.shutdown()


def test_same_turn_explicit_mem0_add_deduplicates_sync_turn(plugin, monkeypatch):
    provider, backend = _make_provider(plugin, monkeypatch, {"sync_enabled": True})
    try:
        provider.on_turn_start(1, "记住我偏好使用 uv 管理 Python 环境")
        res = json.loads(provider.handle_tool_call("mem0_add", {"content": "我偏好使用 uv 管理 Python 环境"}))
        assert "error" not in res
        assert backend.add.call_count == 1

        # Same turn sync_turn should be skipped as covered by explicit mem0_add
        provider.sync_turn("记住我偏好使用 uv 管理 Python 环境。", "好的，我已经记住了。")
        assert backend.add.call_count == 1
        assert provider._last_sync_status == "skipped_covered_by_explicit_add"

        # Next turn clears _turn_added_texts so syncing works again
        provider.on_turn_start(2, "我平时用 PostgreSQL 作为主数据库，不喜欢 MySQL。")
        provider.sync_turn("我平时用 PostgreSQL 作为主数据库，不喜欢 MySQL。", "好的，已记录。")
        if provider._sync_thread:
            provider._sync_thread.join(timeout=5)
        assert backend.add.call_count == 2
    finally:
        provider.shutdown()


def test_normalize_workspace(plugin, tmp_path):
    filters = importlib.import_module(f"{plugin.__name__}._filters")

    assert filters.normalize_workspace(None) == ""
    assert filters.normalize_workspace("") == ""
    assert filters.normalize_workspace("/") == ""
    assert filters.normalize_workspace(str(Path.home())) == ""

    repo = tmp_path / "My-Repo"
    nested = repo / "src" / "pkg"
    nested.mkdir(parents=True)
    (repo / ".git").mkdir()
    assert filters.normalize_workspace(str(nested)) == "my-repo"

    plain = tmp_path / "PlainDir"
    plain.mkdir()
    assert filters.normalize_workspace(str(plain)) == "plaindir"
