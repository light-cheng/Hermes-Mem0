"""Tests for Hermes Desktop/Dashboard declarative config schema (v0.1.2)."""

from __future__ import annotations

import ast
import dataclasses
import importlib.util
import json
import stat
import sys
from pathlib import Path

import pytest

from plugins.memory.config_schema import (
    KIND_BOOL,
    KIND_JSON,
    KIND_NUMBER,
    KIND_SECRET,
    KIND_SELECT,
    KIND_TEXT,
    STORAGE_PROVIDER,
    ProviderConfigSchema,
    ProviderFieldOption,
    _schema_from_record,
)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "config_schema.py"
VALID_KINDS = {KIND_TEXT, KIND_SELECT, KIND_SECRET, KIND_BOOL, KIND_NUMBER, KIND_JSON}


def _load_schema_module():
    spec = importlib.util.spec_from_file_location("_test_hermes_mem0_config_schema", SCHEMA_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_provider_module():
    import importlib

    return importlib.import_module("Hermes-Mem0") if "Hermes-Mem0" in sys.modules else _load_init_direct()


def _load_init_direct():
    pkg_name = "_test_hermes_mem0_pkg"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        ROOT / "__init__.py",
        submodule_search_locations=[str(ROOT)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def provider_mod(monkeypatch):
    mod = _load_init_direct()
    # Default to clean env/secret scope in unit tests unless overridden per test.
    monkeypatch.setattr(mod, "get_secret", lambda key, default="": default)
    return mod


# ── Pure-data schema contract ────────────────────────────────────────────────


def test_config_schema_imports_only_pure_data_module():
    tree = ast.parse(SCHEMA_PATH.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            pytest.fail(f"Unexpected bare import in config_schema.py: {[a.name for a in node.names]}")
        if isinstance(node, ast.ImportFrom):
            assert node.module in {"__future__", "plugins.memory.config_schema"}, (
                f"config_schema.py must only import from plugins.memory.config_schema, got {node.module!r}"
            )


def test_config_schema_loads_without_runtime_and_roundtrips_host_record():
    before_modules = set(sys.modules)
    mod = _load_schema_module()
    after_modules = set(sys.modules) - before_modules
    assert not any(m.startswith(("mem0", "httpx", "qdrant_client")) for m in after_modules)

    schema = getattr(mod, "CONFIG_SCHEMA", None)
    assert isinstance(schema, ProviderConfigSchema)
    assert schema.name == "hermes-mem0"
    assert schema.label == "Hermes Mem0"
    assert schema.storage == STORAGE_PROVIDER
    assert schema.docs_url == "https://github.com/light-cheng/Hermes-Mem0#configuration"

    keys = [f.key for f in schema.fields]
    assert len(keys) == len(set(keys)), "Duplicate field keys in CONFIG_SCHEMA"
    for field in schema.fields:
        assert field.kind in VALID_KINDS
        assert field.group in {"Connection", "Sync & Pre-compress", "Prefetch & Retrieval"}
        if field.kind == KIND_SELECT:
            assert field.options
            assert all(isinstance(opt, ProviderFieldOption) for opt in field.options)
            assert field.default in field.allowed_values()
        if field.kind == KIND_SECRET:
            assert field.env_key == "MEM0_API_KEY"

    inline_keys = {f.key for f in schema.inline_fields()}
    assert {"mode", "user_id", "api_key", "sync_enabled", "pre_compress_enabled", "prefetch_min_score", "prefetch_max_tokens", "hybrid_search"} <= inline_keys

    # Round-trip through Hermes's plugin-host IPC record decoder.
    rebuilt = _schema_from_record(dataclasses.asdict(schema))
    assert rebuilt == schema


def test_schema_keys_match_provider_declared_keys(provider_mod):
    schema = _load_schema_module().CONFIG_SCHEMA
    schema_keys = {f.key for f in schema.fields}
    assert schema_keys == provider_mod._DECLARED_CONFIG_KEYS


# ── read_config_fields() ─────────────────────────────────────────────────────


def test_read_config_fields_empty_home_and_placeholders(provider_mod, tmp_path):
    provider = provider_mod.Mem0MemoryProvider()
    result = provider.read_config_fields(str(tmp_path))
    assert result["values"] == {}
    placeholders = result["placeholders"]
    assert placeholders["user_id"] == "hermes-user"
    assert placeholders["agent_id"] == "hermes"
    assert placeholders["sync_max_chars"] == "3000"
    assert placeholders["prefetch_min_score"] == "0.35"
    assert placeholders["workspace_boost"] == "1.1"
    assert placeholders["agent_scope"] == "boost"
    assert placeholders["agent_boost"] == "1.1"


def test_read_config_fields_layering_and_falsy_values(provider_mod, tmp_path):
    (tmp_path / "mem0.json").write_text(
        json.dumps({
            "mode": "oss",
            "user_id": "legacy-user",
            "agent_id": "legacy-agent",
            "sync_enabled": True,
            "prefetch_top_k": 15,
            "oss": {
                "embedder": {"provider": "ollama", "config": {"model": "bge-small-zh-v1.5:f16"}},
                "llm": {"provider": "openai", "config": {"api_key": "sk-secret-llm-1234"}},
            },
        }),
        encoding="utf-8",
    )
    (tmp_path / "hermes-mem0.json").write_text(
        json.dumps({
            "user_id": "override-user",
            "sync_enabled": False,
            "prefetch_max_tokens": 0,
            "hybrid_search": True,
        }),
        encoding="utf-8",
    )

    provider = provider_mod.Mem0MemoryProvider()
    result = provider.read_config_fields(str(tmp_path))
    values = result["values"]
    assert values["mode"] == "oss"
    assert values["user_id"] == "override-user"
    assert values["agent_id"] == "legacy-agent"
    assert values["sync_enabled"] is False
    assert values["prefetch_max_tokens"] == 0
    assert values["prefetch_top_k"] == 15
    assert values["hybrid_search"] is True
    # Nested OSS secrets must be redacted.
    assert values["oss"]["llm"]["config"]["api_key"] == "__REDACTED__"
    assert "sk-secret-llm-1234" not in json.dumps(result)
    # Placeholder infers 450 for 512-token embedder.
    assert result["placeholders"]["sync_max_chars"] == "450"


def test_read_config_fields_secret_and_env_fallbacks(provider_mod, monkeypatch, tmp_path):
    env_map = {
        "MEM0_MODE": "platform",
        "MEM0_HOST": "https://mem0.internal.example",
        "MEM0_API_KEY": "sk-platform-secret-9999",
    }
    monkeypatch.setattr(provider_mod, "get_secret", lambda key, default="": env_map.get(key, default))

    provider = provider_mod.Mem0MemoryProvider()
    result = provider.read_config_fields(str(tmp_path))
    assert result["values"]["mode"] == "platform"
    assert result["values"]["host"] == "https://mem0.internal.example"
    # Only a boolean presence marker is returned; raw secret never leaves read_config_fields.
    assert result["values"]["api_key"] is True
    assert "sk-platform-secret-9999" not in json.dumps(result)


def test_read_config_fields_handles_unscoped_secret_error(provider_mod, monkeypatch, tmp_path):
    def _raise_unscoped(key, default=""):
        raise RuntimeError("unscoped multiplex caller")

    monkeypatch.setattr(provider_mod, "get_secret", _raise_unscoped)
    (tmp_path / "hermes-mem0.json").write_text(json.dumps({"mode": "oss"}), encoding="utf-8")

    provider = provider_mod.Mem0MemoryProvider()
    result = provider.read_config_fields(str(tmp_path))
    assert result["values"]["mode"] == "oss"
    assert "api_key" not in result["values"]


# ── write_config_fields() ────────────────────────────────────────────────────


def test_write_config_fields_roundtrip_types_and_permissions(provider_mod, tmp_path):
    provider = provider_mod.Mem0MemoryProvider()
    provider.write_config_fields(
        {
            "mode": "oss",
            "user_id": "alice",
            "agent_id": "hermes-dev",
            "sync_enabled": False,
            "pre_compress_enabled": True,
            "sync_max_chars": 2500,
            "sync_allowed_contexts": ["primary", "Subagent"],
            "sync_filter_enabled": False,
            "sync_skip_bot_turns": False,
            "sync_dedup_threshold": 0.8,
            "pre_compress_max_messages": 25,
            "pre_compress_max_chars": 8000,
            "prefetch_min_score": 0.4,
            "prefetch_max_tokens": 1200,
            "prefetch_top_k": 12,
            "prefetch_max_chars": 1000,
            "prefetch_low_context_tokens": 3000,
            "prefetch_skip_tokens": 1000,
            "add_dedup_threshold": 0.9,
            "workspace_boost": 1.25,
            "agent_scope": "strict",
            "agent_boost": 1.3,
            "hybrid_search": True,
            "rerank": False,
            "oss": {
                "vector_store": {"provider": "qdrant", "config": {"collection_name": "mem0_test"}},
                "llm": {"provider": "openai", "config": {"api_key": "sk-oss-key-1234"}},
            },
        },
        str(tmp_path),
    )

    cfg_path = tmp_path / "hermes-mem0.json"
    assert cfg_path.exists()
    assert stat.S_IMODE(cfg_path.stat().st_mode) == 0o600

    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["mode"] == "oss"
    assert saved["sync_enabled"] is False
    assert saved["sync_allowed_contexts"] == ["primary", "subagent"]
    assert saved["prefetch_top_k"] == 12
    assert saved["workspace_boost"] == 1.25
    assert saved["agent_scope"] == "strict"
    assert saved["agent_boost"] == 1.3
    assert saved["sync_skip_bot_turns"] is False
    assert saved["oss"]["llm"]["config"]["api_key"] == "sk-oss-key-1234"

    # Re-reading returns all values with OSS secret redacted.
    read_back = provider.read_config_fields(str(tmp_path))["values"]
    assert read_back["sync_enabled"] is False
    assert read_back["hybrid_search"] is True
    assert read_back["oss"]["llm"]["config"]["api_key"] == "__REDACTED__"


def test_write_config_fields_preserves_legacy_oss_and_redacted_secrets(provider_mod, tmp_path):
    legacy_oss = {
        "vector_store": {"provider": "qdrant", "config": {"collection_name": "mem0"}},
        "llm": {"provider": "openai", "config": {"model": "gpt-5-mini", "api_key": "sk-keep-me-5678"}},
    }
    (tmp_path / "mem0.json").write_text(json.dumps({"mode": "oss", "oss": legacy_oss}), encoding="utf-8")

    provider = provider_mod.Mem0MemoryProvider()
    # Saving a single toggle must bootstrap/preserve oss from mem0.json.
    provider.write_config_fields({"hybrid_search": True}, str(tmp_path))
    saved = json.loads((tmp_path / "hermes-mem0.json").read_text(encoding="utf-8"))
    assert saved["hybrid_search"] is True
    assert saved["oss"] == legacy_oss

    # Submitting redacted oss back with a model edit preserves the original secret.
    read_oss = provider.read_config_fields(str(tmp_path))["values"]["oss"]
    assert read_oss["llm"]["config"]["api_key"] == "__REDACTED__"
    read_oss["llm"]["config"]["model"] = "gpt-5-nano"
    provider.write_config_fields({"oss": json.dumps(read_oss)}, str(tmp_path))

    updated = json.loads((tmp_path / "hermes-mem0.json").read_text(encoding="utf-8"))
    assert updated["oss"]["llm"]["config"]["model"] == "gpt-5-nano"
    assert updated["oss"]["llm"]["config"]["api_key"] == "sk-keep-me-5678"


def test_write_config_fields_none_clears_and_never_persists_api_key(provider_mod, tmp_path):
    cfg_path = tmp_path / "hermes-mem0.json"
    cfg_path.write_text(
        json.dumps({
            "mode": "platform",
            "host": "https://old.example",
            "api_key": "sk-legacy-plaintext",
            "prefetch_top_k": 20,
        }),
        encoding="utf-8",
    )

    provider = provider_mod.Mem0MemoryProvider()
    provider.write_config_fields(
        {"api_key": "sk-new-secret-to-env", "host": None, "prefetch_top_k": None},
        str(tmp_path),
    )

    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "api_key" not in saved
    assert "host" not in saved
    assert "prefetch_top_k" not in saved
    assert saved["mode"] == "platform"


def test_write_config_fields_explicit_none_oss_does_not_inherit_legacy(provider_mod, tmp_path):
    (tmp_path / "mem0.json").write_text(
        json.dumps({"oss": {"vector_store": {"provider": "qdrant"}}}),
        encoding="utf-8",
    )
    provider = provider_mod.Mem0MemoryProvider()
    provider.write_config_fields({"mode": "platform", "oss": None}, str(tmp_path))
    saved = json.loads((tmp_path / "hermes-mem0.json").read_text(encoding="utf-8"))
    assert "oss" not in saved
    assert saved["mode"] == "platform"


# ── Validation errors (ValueError -> HTTP 400) ───────────────────────────────


@pytest.mark.parametrize(
    "bad_values",
    [
        {"mode": "invalid"},
        {"mode": 123},
        {"prefetch_min_score": -0.1},
        {"prefetch_min_score": 1.5},
        {"prefetch_min_score": float("nan")},
        {"prefetch_min_score": True},
        {"prefetch_top_k": 0},
        {"prefetch_top_k": 51},
        {"prefetch_top_k": 3.5},
        {"prefetch_top_k": False},
        {"workspace_boost": 0.9},
        {"workspace_boost": float("inf")},
        {"agent_scope": "invalid"},
        {"agent_scope": 123},
        {"agent_boost": 0.9},
        {"agent_boost": float("nan")},
        {"agent_boost": True},
        {"sync_skip_bot_turns": "maybe"},
        {"sync_skip_bot_turns": 1},
        {"sync_dedup_threshold": -0.01},
        {"sync_dedup_threshold": 1.01},
        {"add_dedup_threshold": 2.0},
        {"pre_compress_max_messages": 0},
        {"pre_compress_max_chars": 0},
        {"prefetch_low_context_tokens": -1},
        {"prefetch_skip_tokens": -5},
        {"oss": "{not-valid-json"},
        {"oss": [1, 2, 3]},
        {"sync_allowed_contexts": "[bad-json"},
        {"sync_allowed_contexts": {"a": 1}},
        {"sync_allowed_contexts": [123]},
        {"sync_allowed_contexts": [""]},
        {"hybrid_search": "maybe"},
        {"sync_enabled": 1},
        {"unknown_field": "x"},
    ],
)
def test_write_config_fields_rejects_invalid_values(provider_mod, tmp_path, bad_values):
    cfg_path = tmp_path / "hermes-mem0.json"
    cfg_path.write_text(json.dumps({"mode": "oss"}), encoding="utf-8")

    provider = provider_mod.Mem0MemoryProvider()
    with pytest.raises(ValueError):
        provider.write_config_fields(bad_values, str(tmp_path))

    # Original file must remain untouched after a rejected write.
    assert json.loads(cfg_path.read_text(encoding="utf-8")) == {"mode": "oss"}


def test_write_config_fields_refuses_corrupted_json_file(provider_mod, tmp_path):
    cfg_path = tmp_path / "hermes-mem0.json"
    cfg_path.write_text("{corrupted", encoding="utf-8")

    provider = provider_mod.Mem0MemoryProvider()
    with pytest.raises(ValueError):
        provider.write_config_fields({"hybrid_search": True}, str(tmp_path))
    assert cfg_path.read_text(encoding="utf-8") == "{corrupted"


# ── Wire compatibility with Hermes memory_providers helpers ──────────────────


def test_hermes_web_router_coercion_and_serialization_compatibility(provider_mod, tmp_path):
    from hermes_cli.web_routers.memory_providers import (
        _UNSET,
        _coerce_field_value,
        _serialize_field_value,
    )

    schema = _load_schema_module().CONFIG_SCHEMA
    by_key = {f.key: f for f in schema.fields}

    submitted = {
        "mode": _coerce_field_value(by_key["mode"], "oss"),
        "hybrid_search": _coerce_field_value(by_key["hybrid_search"], "true"),
        "prefetch_min_score": _coerce_field_value(by_key["prefetch_min_score"], "0.42"),
        "prefetch_top_k": _coerce_field_value(by_key["prefetch_top_k"], "15"),
        "sync_allowed_contexts": _coerce_field_value(by_key["sync_allowed_contexts"], '["primary"]'),
        "host": None if _coerce_field_value(by_key["host"], "") is _UNSET else "unexpected",
    }

    provider = provider_mod.Mem0MemoryProvider()
    provider.write_config_fields(submitted, str(tmp_path))

    stored = provider.read_config_fields(str(tmp_path))["values"]
    assert _serialize_field_value(by_key["mode"], stored.get("mode")) == "oss"
    assert _serialize_field_value(by_key["hybrid_search"], stored.get("hybrid_search")) == "true"
    assert _serialize_field_value(by_key["prefetch_min_score"], stored.get("prefetch_min_score")) == "0.42"
    assert _serialize_field_value(by_key["prefetch_top_k"], stored.get("prefetch_top_k")) == "15"
    assert _serialize_field_value(by_key["sync_allowed_contexts"], stored.get("sync_allowed_contexts")) == '["primary"]'
