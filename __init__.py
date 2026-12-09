"""Mem0 memory plugin — MemoryProvider interface.

Server-side fact extraction and semantic search via the Mem0 Platform API (cloud), a
self-hosted Mem0 server (MEM0_HOST, HTTP), or OSS Memory. Secrets live in $HERMES_HOME/.env
(MEM0_API_KEY, MEM0_HOST); settings in $HERMES_HOME/mem0.json via `hermes memory setup`:
mode ("platform"|"oss"), host, user_id (canonical id across gateways; unset → gateway-native
id), agent_id. MEM0_* env vars remain a fallback.
"""

from __future__ import annotations

import atexit
from datetime import datetime, timezone
import json
import logging
import math
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, Dict, List

from agent.memory_provider import MemoryProvider, spawn_context_thread
try:
    from agent.memory_provider import PRE_COMPRESS_CHECKPOINT_API_VERSION
except ImportError:
    PRE_COMPRESS_CHECKPOINT_API_VERSION = 2
try:
    from agent.memory_provider import RecallStatus
except ImportError:
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class RecallStatus:  # type: ignore[no-redef]
        provider_label: str
        count: int
        glyph: str = "🧠"
from agent.secret_scope import get_secret
from tools.registry import tool_error
from utils import atomic_json_write, read_json_or_empty

if __package__:
    from ._backend import _extract_oss_secrets, _sanitize_error
    from ._filters import (
        DEFAULT_SYNC_MAX_CHARS_MODERN,
        clean_pre_compress_messages,
        estimate_tokens,
        infer_default_sync_max_chars,
        normalize_for_dedup,
        normalize_workspace,
        should_sync_turn,
        strip_memory_context,
        text_similarity,
    )
else:
    from _backend import _extract_oss_secrets, _sanitize_error
    from _filters import (
        DEFAULT_SYNC_MAX_CHARS_MODERN,
        clean_pre_compress_messages,
        estimate_tokens,
        infer_default_sync_max_chars,
        normalize_for_dedup,
        normalize_workspace,
        should_sync_turn,
        strip_memory_context,
        text_similarity,
    )

logger = logging.getLogger(__name__)

# Circuit breaker: after _BREAKER_THRESHOLD consecutive failures, pause API
# calls for _BREAKER_COOLDOWN_SECS to avoid hammering a down server.
_BREAKER_THRESHOLD, _BREAKER_COOLDOWN_SECS, _PREFETCH_WAIT_SECS = 5, 120, 3
_CLIENT_ERROR_TYPES = ("MemoryNotFoundError", "ValidationError")
# Placeholder user_id. initialize() treats it as "no operator-configured user_id"
# so legacy mem0.json files written by the wizard don't override gateway-native ids.
_DEFAULT_USER_ID = "hermes-user"
_DEFAULT_AGENT_ID = "hermes"

# sync_turn sends the whole turn to the backend for fact extraction. OSS embedding
# models often have small context windows (bge-small-zh-v1.5: 512 tokens ≈ 500 chars;
# jina-embeddings-v3: 8192), and oversized turns make backend.add() raise — Ollama
# answers HTTP 500, hosted APIs return INPUT_TOKEN_LIMIT_EXCEEDED — which _try only
# logs, silently dropping the turn's memory extraction. Cap each message up front.
# The default fits a 512-token embedder (measured: 450 OK, 600 -> HTTP 500 on
# bge-small-zh-v1.5:f16); ``sync_max_chars`` in mem0.json raises it for larger windows.
_SYNC_MSG_MAX_CHARS = DEFAULT_SYNC_MAX_CHARS_MODERN
# Prefetch embeds the inbound turn message to recall relevant user facts before
# generation. Cron prompts and pasted logs can span 4k-17k+ tokens while only
# the leading context is needed for recall; ``prefetch_max_chars`` in mem0.json
# overrides this cap (<= 0 disables truncation).
_PREFETCH_MAX_CHARS = 1500

_DEFAULT_SYNC_ALLOWED_CONTEXTS = frozenset({"primary"})
_DEFAULT_SYNC_DEDUP_THRESHOLD = 0.85
_DEFAULT_PREFETCH_TOP_K = 10
_DEFAULT_PREFETCH_MIN_SCORE = 0.35
_DEFAULT_PREFETCH_MAX_TOKENS = 1800
_DEFAULT_PREFETCH_LOW_CONTEXT_TOKENS = 4000
_DEFAULT_PREFETCH_SKIP_TOKENS = 1500
_DEFAULT_PRE_COMPRESS_MAX_MESSAGES = 40
_DEFAULT_PRE_COMPRESS_MAX_CHARS = 12000
_DEFAULT_ADD_DEDUP_THRESHOLD = 0.92
_DEFAULT_WORKSPACE_BOOST = 1.1
_DEFAULT_AGENT_SCOPE = "boost"
_DEFAULT_AGENT_BOOST = 1.1

_OSS_SECRET_KEYS = frozenset({"api_key", "password", "secret", "token"})
_OSS_REDACTED_SENTINEL = "__REDACTED__"
_VALID_MODES = frozenset({"platform", "oss"})
_VALID_AGENT_SCOPES = frozenset({"global", "boost", "strict"})
_TEXT_CONFIG_KEYS = frozenset({"user_id", "agent_id", "host"})
_BOOL_CONFIG_KEYS = frozenset({
    "rerank",
    "sync_enabled",
    "pre_compress_enabled",
    "sync_filter_enabled",
    "sync_skip_bot_turns",
    "hybrid_search",
})
_INT_CONFIG_BOUNDS: dict[str, tuple[int | None, int | None]] = {
    "sync_max_chars": (None, None),
    "pre_compress_max_messages": (1, None),
    "pre_compress_max_chars": (1, None),
    "prefetch_top_k": (1, 50),
    "prefetch_max_chars": (None, None),
    "prefetch_max_tokens": (None, None),
    "prefetch_low_context_tokens": (0, None),
    "prefetch_skip_tokens": (0, None),
}
_FLOAT_CONFIG_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "sync_dedup_threshold": (0.0, 1.0),
    "prefetch_min_score": (0.0, 1.0),
    "add_dedup_threshold": (0.0, 1.0),
    "workspace_boost": (1.0, None),
    "agent_boost": (1.0, None),
}
_DECLARED_CONFIG_KEYS = (
    frozenset({"mode", "api_key", "oss", "sync_allowed_contexts", "agent_scope"})
    | _TEXT_CONFIG_KEYS
    | _BOOL_CONFIG_KEYS
    | frozenset(_INT_CONFIG_BOUNDS)
    | frozenset(_FLOAT_CONFIG_BOUNDS)
)


def _safe_get_secret(name: str, default: str = "") -> str:
    """Read an env/profile secret safely; returns ``default`` if unscoped."""
    try:
        val = get_secret(name, default)
    except Exception:
        return default
    return default if val is None else str(val)


def _redact_oss_secrets(obj: Any) -> Any:
    """Recursively mask secret fields in an OSS config block for UI display."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in _OSS_SECRET_KEYS and isinstance(v, str) and v:
                out[k] = _OSS_REDACTED_SENTINEL
            else:
                out[k] = _redact_oss_secrets(v)
        return out
    if isinstance(obj, list):
        return [_redact_oss_secrets(item) for item in obj]
    return obj


def _restore_redacted_oss_secrets(new_obj: Any, existing_obj: Any) -> Any:
    """Restore unchanged ``__REDACTED__`` placeholders from the existing OSS config."""
    if isinstance(new_obj, dict):
        existing_dict = existing_obj if isinstance(existing_obj, dict) else {}
        out: dict[str, Any] = {}
        for k, v in new_obj.items():
            if (
                isinstance(k, str)
                and k.lower() in _OSS_SECRET_KEYS
                and v == _OSS_REDACTED_SENTINEL
                and k in existing_dict
            ):
                out[k] = existing_dict[k]
            else:
                out[k] = _restore_redacted_oss_secrets(v, existing_dict.get(k))
        return out
    if isinstance(new_obj, list):
        existing_list = existing_obj if isinstance(existing_obj, list) else []
        return [
            _restore_redacted_oss_secrets(item, existing_list[i] if i < len(existing_list) else None)
            for i, item in enumerate(new_obj)
        ]
    return new_obj


def _read_json_dict_strict(path: Path) -> dict[str, Any]:
    """Read a JSON object from ``path``; missing -> ``{}``, invalid JSON/non-dict -> ``ValueError``."""
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path.name}")
    return data


def _validate_bool_field(key: str, raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low == "true":
            return True
        if low == "false":
            return False
    raise ValueError(f"Invalid boolean value for '{key}': {raw!r}")


def _validate_int_field(key: str, raw: Any, min_val: int | None, max_val: int | None) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"Invalid integer value for '{key}': {raw!r}")
    if isinstance(raw, int):
        val = raw
    elif isinstance(raw, float):
        if not math.isfinite(raw) or not raw.is_integer():
            raise ValueError(f"'{key}' must be an integer, got {raw!r}")
        val = int(raw)
    elif isinstance(raw, str):
        try:
            num = float(raw.strip())
        except ValueError as exc:
            raise ValueError(f"Invalid integer value for '{key}': {raw!r}") from exc
        if not math.isfinite(num) or not num.is_integer():
            raise ValueError(f"'{key}' must be an integer, got {raw!r}")
        val = int(num)
    else:
        raise ValueError(f"Invalid integer value for '{key}': {raw!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"'{key}' must be at least {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"'{key}' must be at most {max_val}, got {val}")
    return val


def _validate_float_field(key: str, raw: Any, min_val: float | None, max_val: float | None) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"Invalid number for '{key}': {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid number for '{key}': {raw!r}") from exc
    if not math.isfinite(val):
        raise ValueError(f"'{key}' must be a finite number, got {raw!r}")
    if min_val is not None and val < min_val:
        raise ValueError(f"'{key}' must be at least {min_val}, got {val}")
    if max_val is not None and val > max_val:
        raise ValueError(f"'{key}' must be at most {max_val}, got {val}")
    return val


def _validate_oss_field(raw: Any, existing_oss: Any) -> dict[str, Any]:
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(parsed, dict):
        raise ValueError("'oss' must be a JSON object")
    return _restore_redacted_oss_secrets(parsed, existing_oss)


def _validate_allowed_contexts_field(raw: Any) -> list[str]:
    parsed = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(parsed, list) or not all(isinstance(item, str) and item.strip() for item in parsed):
        raise ValueError("'sync_allowed_contexts' must be a JSON array of non-empty strings")
    return [item.strip().lower() for item in parsed]


# Sentence ends recognized when trimming a synced message. Deliberately unordered:
# the LAST boundary of ANY kind wins, so one CJK stop early in a mixed-script turn
# cannot outrank a Latin stop near the end of the window. ``".\n"`` is not listed —
# its index can never exceed the bare ``"."`` it starts with.
_SYNC_SENTENCE_ENDS = ("。", "！", "？", ".", "!", "?")


def _truncate_for_sync(text: str, max_len: int = _SYNC_MSG_MAX_CHARS) -> str:
    """Cap a synced message at its last sentence boundary within ``max_len``.

    Short messages pass through unchanged; long ones keep the last complete
    sentence inside the window so fact extraction still sees coherent statements,
    with a hard cut as fallback when no boundary exists (or one only appears in
    the first third of the window, which usually means unsegmented input).
    """
    if len(text) <= max_len:
        return text
    window = text[:max_len]
    cut = max(window.rfind(sep) for sep in _SYNC_SENTENCE_ENDS)
    if cut > max_len // 3:
        return text[:cut + 1]
    return text[:max_len]


def _is_client_error(exc: Exception) -> bool:
    """True for user-caused errors (bad ID, not found) that should NOT trip circuit breaker."""
    err_str = str(exc).lower()
    return type(exc).__name__ in _CLIENT_ERROR_TYPES or any(s in err_str for s in ("404", "not found", "valid uuid"))


def _parse_bool(cfg: dict, key: str, default: bool) -> bool:
    raw = cfg.get(key)
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    logger.warning("Invalid boolean config for %s=%r; falling back to %s", key, raw, default)
    return default


def _parse_int(
    cfg: dict,
    key: str,
    default: int,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    raw = cfg.get(key)
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        logger.warning("Invalid integer config for %s=%r; falling back to %s", key, raw, default)
        return default
    try:
        val = int(raw)
    except (ValueError, TypeError):
        logger.warning("Invalid integer config for %s=%r; falling back to %s", key, raw, default)
        return default
    if min_val is not None and val < min_val:
        logger.warning("Config %s=%d below minimum %d; clamping to %d", key, val, min_val, min_val)
        return min_val
    if max_val is not None and val > max_val:
        logger.warning("Config %s=%d above maximum %d; clamping to %d", key, val, max_val, max_val)
        return max_val
    return val


def _parse_float(
    cfg: dict,
    key: str,
    default: float,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    raw = cfg.get(key)
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        logger.warning("Invalid float config for %s=%r; falling back to %s", key, raw, default)
        return default
    try:
        val = float(raw)
    except (ValueError, TypeError):
        logger.warning("Invalid float config for %s=%r; falling back to %s", key, raw, default)
        return default
    if not math.isfinite(val):
        logger.warning("Non-finite float config for %s=%r; falling back to %s", key, raw, default)
        return default
    if min_val is not None and val < min_val:
        logger.warning("Config %s=%s below minimum %s; clamping to %s", key, val, min_val, min_val)
        return min_val
    if max_val is not None and val > max_val:
        logger.warning("Config %s=%s above maximum %s; clamping to %s", key, val, max_val, max_val)
        return max_val
    return val


def _parse_allowed_contexts(cfg: dict, key: str, default: frozenset[str]) -> set[str]:
    raw = cfg.get(key)
    if raw is None or raw == "":
        return set(default)
    if isinstance(raw, str):
        items = [part.strip().lower() for part in raw.split(",") if part.strip()]
        return set(items) if items else set(default)
    if isinstance(raw, (list, tuple, set, frozenset)):
        if all(isinstance(item, str) for item in raw):
            return {item.strip().lower() for item in raw if item.strip()}
    logger.warning("Invalid list config for %s=%r; falling back to %s", key, raw, sorted(default))
    return set(default)


def _parse_agent_scope(cfg: dict, key: str = "agent_scope", default: str = _DEFAULT_AGENT_SCOPE) -> str:
    raw = cfg.get(key)
    if raw is None or raw == "":
        return default
    if isinstance(raw, str):
        val = raw.strip().lower()
        if val in _VALID_AGENT_SCOPES:
            return val
    logger.warning("Invalid %s=%r; falling back to %s", key, raw, default)
    return default


def _profile_name_from_home(hermes_home: str | Path | None) -> str:
    """Return profile name when ``hermes_home`` is under ``.../profiles/<name>``."""
    if not hermes_home:
        return ""
    try:
        p = Path(str(hermes_home))
        if p.parent.name == "profiles" and p.name.strip():
            return p.name.strip()
    except Exception:
        pass
    return ""


def _load_config() -> dict:
    """Env vars provide defaults; $HERMES_HOME/mem0.json and $HERMES_HOME/hermes-mem0.json
    override individual keys in order (env < mem0.json < hermes-mem0.json).
    Layering avoids a silent failure when a JSON file exists but lacks fields
    like ``api_key`` that the user set in ``.env``, while preserving seamless
    compatibility with existing ``mem0.json`` configurations."""
    from hermes_constants import get_hermes_home

    # Identity (user/agent id), host and mode are .env values like the key: read them through the
    # profile scope too, or a secondary profile's memories land in the default profile's account.
    # A scope-less multiplex caller raises here on purpose — that is a spawn-site bug, and
    # swallowing it would silently route the turn's memories to the default profile.
    config = {"mode": get_secret("MEM0_MODE", "") or "platform", "host": get_secret("MEM0_HOST", "") or "",
              "agent_id": get_secret("MEM0_AGENT_ID", "") or _DEFAULT_AGENT_ID, "oss": {}}
    if user_id := get_secret("MEM0_USER_ID", ""):  # only when explicitly configured, so initialize() can fall back to the gateway-native id
        config["user_id"] = user_id
    hermes_home = get_hermes_home()
    merged_file_cfg = {
        **read_json_or_empty(hermes_home / "mem0.json"),
        **read_json_or_empty(hermes_home / "hermes-mem0.json"),
    }
    config.update({k: v for k, v in merged_file_cfg.items() if v is not None and v != ""})
    # MEM0_API_KEY authenticates the Platform and self-hosted HTTP backends; pure OSS mode builds its
    # backend from the local ``oss`` config and has no platform credential to resolve, so a profile
    # scope WITHOUT the key must still load an OSS config (#99121 as it stands today: the caller is
    # scoped, the scope is just empty). Decided after mem0.json overrode the env defaults because
    # the file may be what selects ``oss``. Scope-less callers already raised above.
    if config.get("mode", "platform") == "oss":
        config.setdefault("api_key", "")
    elif not config.get("api_key"):
        config["api_key"] = get_secret("MEM0_API_KEY", "")
    return config


def _parse_bool_arg(raw: Any, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no", ""):
            return False
    return bool(raw)


def _parse_int_arg(raw: Any, default: int) -> int:
    if raw is None:
        return default
    if isinstance(raw, (bool, float)):
        raise ValueError("not an integer")
    return int(raw)


def _schema(name: str, description: str, properties: dict[str, tuple[str, str]], required: list[str]) -> dict:
    props = {k: {"type": t, "description": d} for k, (t, d) in properties.items()}
    return {"name": name, "description": description, "parameters": {"type": "object", "properties": props, "required": required}}


TOOL_SCHEMAS = [
    _schema("mem0_search", "Search the user's memories by meaning; returns facts ranked by relevance. Use this before answering any question that may depend on what you know about the user (preferences, facts, history, people, projects, past decisions). For multi-part or multi-hop questions, call it several times — vary the wording and run follow-up searches on what earlier results reveal; one search is rarely enough.",
            {"query": ("string", "What to search for."), "top_k": ("integer", "Max results (default: 10, max: 50)."), "rerank": ("boolean", "Rerank results for relevance (default: false, platform mode only).")}, ["query"]),
    _schema("mem0_add", "Store a durable fact about the user, verbatim by default (no LLM extraction). Checks for highly similar existing memories before writing unless force=true or infer=true. Call this the moment the user states a lasting preference, correction, decision, or personal detail worth recalling on future turns — don't wait to be asked to remember. Skip transient chit-chat and facts you've already stored.",
            {
                "content": ("string", "The fact to store."),
                "infer": ("boolean", "Use server-side LLM fact extraction/merging instead of verbatim storage (default: false)."),
                "force": ("boolean", "Skip pre-write similarity duplicate check and store anyway (default: false)."),
            }, ["content"]),
    _schema("mem0_update", "Replace the text of an existing memory by its ID (take the ID from a mem0_search result). Use when a stored fact has changed or was wrong — correct it in place instead of adding a duplicate.",
            {"memory_id": ("string", "Memory UUID to update."), "text": ("string", "New text content.")}, ["memory_id", "text"]),
    _schema("mem0_delete", "Delete a memory by its ID (take the ID from a mem0_search result). Use when a stored fact is obsolete or the user asks you to forget it; prefer mem0_update if the fact merely changed.",
            {"memory_id": ("string", "Memory UUID to delete.")}, ["memory_id"]),
    _schema("mem0_list", "List stored memories for the current user with pagination. Useful for browsing or auditing saved memories.",
            {
                "limit": ("integer", "Max memories to return (default: 20, max: 100)."),
                "offset": ("integer", "Number of memories to skip for pagination (default: 0)."),
            }, []),
    _schema("mem0_status", "Inspect Mem0 memory provider health, mode, circuit breaker state, memory count, and last recall/sync status. Read-only diagnostic tool.",
            {}, []),
]

_PROMPT_BODY = (
    "You have persistent memory of this user from past conversations. You should call mem0_search before answering anything that could depend on prior context (the user's preferences, facts, history, people, projects, or earlier decisions) — do not rely on the chat window alone, and do not assume you have no memory.\n"
    "For multi-part or multi-hop questions, run several searches with different wording/angles and follow-up searches on what the first results surface; one search is rarely enough. Keep searching until you have every fact the question needs before you answer.\n"
    "Tools: mem0_search to find memories, mem0_add to store facts, mem0_update and mem0_delete to manage by ID, mem0_list to browse stored memories, and mem0_status to check memory health."
)


class Mem0MemoryProvider(MemoryProvider):
    """Mem0 memory with server-side extraction and semantic search (platform, self-hosted or OSS)."""

    pre_compress_checkpoint_api_version = PRE_COMPRESS_CHECKPOINT_API_VERSION

    def __init__(self):
        self._config = self._backend = self._sync_thread = self._prefetch_thread = self._compress_thread = None
        self._compress_threads: list[threading.Thread] = []
        self._mode, self._api_key, self._host, self._user_id, self._agent_id = "platform", "", "", _DEFAULT_USER_ID, _DEFAULT_AGENT_ID
        self._rerank_default, self._channel = False, "cli"  # channel = gateway name (cli/telegram/discord/...)
        self._agent_context = "primary"
        self._agent_scope = _DEFAULT_AGENT_SCOPE
        self._agent_boost = _DEFAULT_AGENT_BOOST
        self._workspace = ""
        self._workspace_boost = _DEFAULT_WORKSPACE_BOOST
        self._hybrid_search = False
        self._sync_enabled = True
        self._sync_max_chars = _SYNC_MSG_MAX_CHARS
        self._sync_allowed_contexts: set[str] = set(_DEFAULT_SYNC_ALLOWED_CONTEXTS)
        self._sync_filter_enabled = True
        self._sync_skip_bot_turns = True
        self._sync_dedup_threshold = _DEFAULT_SYNC_DEDUP_THRESHOLD
        self._turn_author_is_bot: bool = False
        self._prefetch_max_chars = _PREFETCH_MAX_CHARS
        self._prefetch_top_k = _DEFAULT_PREFETCH_TOP_K
        self._prefetch_min_score = _DEFAULT_PREFETCH_MIN_SCORE
        self._prefetch_max_tokens = _DEFAULT_PREFETCH_MAX_TOKENS
        self._prefetch_low_context_tokens = _DEFAULT_PREFETCH_LOW_CONTEXT_TOKENS
        self._prefetch_skip_tokens = _DEFAULT_PREFETCH_SKIP_TOKENS
        self._pre_compress_enabled = True
        self._pre_compress_max_messages = _DEFAULT_PRE_COMPRESS_MAX_MESSAGES
        self._pre_compress_max_chars = _DEFAULT_PRE_COMPRESS_MAX_CHARS
        self._add_dedup_threshold = _DEFAULT_ADD_DEDUP_THRESHOLD
        self._prefetch_query = self._prefetch_result = ""
        self._prefetch_count = 0
        self._last_recall_count = 0
        self._last_recall_ts: str | None = None
        self._prefetch_done = self._atexit_registered = False
        self._turn_added_texts: list[str] = []
        self._last_sync_status = "never"
        self._last_sync_ts: str | None = None
        self._consecutive_failures, self._breaker_open_until = 0, 0.0  # circuit breaker state
        self._notice_callback = None
        self._breaker_notice_sent = False
        self._breaker_lock, self._sync_lock, self._prefetch_lock = threading.Lock(), threading.Lock(), threading.Lock()
        self._turn_state_lock, self._compress_lock = threading.Lock(), threading.Lock()

    @property
    def name(self) -> str:
        return "hermes-mem0"

    def is_available(self) -> bool:
        cfg = _load_config()
        if cfg.get("mode", "platform") == "oss":
            return bool(cfg.get("oss", {}).get("vector_store"))
        return bool(cfg.get("api_key") or cfg.get("host"))  # platform needs a key; self-hosted a host (key optional with AUTH_DISABLED)

    def identity_signature(self) -> dict[str, Any]:
        """Return identity-mapping values that bust a cached gateway agent on change.

        Cheap, read-only, and safe on an uninitialized instance.
        """
        try:
            cfg = _load_config()
        except Exception:
            cfg = {}
        mode = cfg.get("mode") if isinstance(cfg.get("mode"), str) and cfg.get("mode").strip() else "platform"
        user_id = cfg.get("user_id") if isinstance(cfg.get("user_id"), str) else ""
        agent_id = cfg.get("agent_id") if isinstance(cfg.get("agent_id"), str) and cfg.get("agent_id").strip() else _DEFAULT_AGENT_ID
        agent_scope = _parse_agent_scope(cfg)
        return {
            "hermes_mem0.mode": mode,
            "hermes_mem0.user_id": user_id,
            "hermes_mem0.agent_id": agent_id,
            "hermes_mem0.agent_scope": agent_scope,
        }

    def on_profile_created(self, profile_name: str, hermes_home: str) -> None:
        """Bootstrap ``hermes-mem0.json`` for a newly created profile from the default profile."""
        try:
            target_home = Path(hermes_home)
            target_path = target_home / "hermes-mem0.json"
            if target_path.exists():
                return

            try:
                import hermes_constants
                default_home = Path(hermes_constants.account_default_hermes_home())
            except Exception:
                default_home = Path.home() / ".hermes"

            if target_home.resolve() == default_home.resolve():
                return

            source_cfg = read_json_or_empty(default_home / "hermes-mem0.json")
            if not source_cfg:
                source_cfg = read_json_or_empty(default_home / "mem0.json")
            if not source_cfg:
                return

            new_cfg = dict(source_cfg)
            new_cfg["agent_id"] = profile_name
            new_cfg.setdefault("agent_scope", _DEFAULT_AGENT_SCOPE)
            new_cfg.setdefault("sync_skip_bot_turns", True)
            target_home.mkdir(parents=True, exist_ok=True)
            atomic_json_write(target_path, new_cfg, mode=0o600)
        except Exception as exc:
            logger.warning("Failed to bootstrap hermes-mem0 config for profile %r: %s", profile_name, exc)

    def save_config(self, values, hermes_home):
        """Merge-write config to $HERMES_HOME/hermes-mem0.json."""
        config_path = Path(hermes_home) / "hermes-mem0.json"
        atomic_json_write(config_path, {**read_json_or_empty(config_path), **values}, mode=0o600)

    def read_config_fields(self, hermes_home: str) -> dict[str, Any]:
        """Return declared config values (layered mem0.json < hermes-mem0.json) and placeholders."""
        home = Path(hermes_home)
        legacy = read_json_or_empty(home / "mem0.json")
        primary = read_json_or_empty(home / "hermes-mem0.json")
        merged: dict[str, Any] = {
            **{k: v for k, v in legacy.items() if v is not None and v != ""},
            **{k: v for k, v in primary.items() if v is not None and v != ""},
        }

        values: dict[str, Any] = {}
        env_fallbacks = {
            "mode": "MEM0_MODE",
            "host": "MEM0_HOST",
            "agent_id": "MEM0_AGENT_ID",
            "user_id": "MEM0_USER_ID",
        }
        for key in _DECLARED_CONFIG_KEYS:
            if key == "api_key":
                continue
            if key in merged:
                val = merged[key]
                if key == "oss":
                    if isinstance(val, dict) and val:
                        values["oss"] = _redact_oss_secrets(val)
                else:
                    values[key] = val
            elif key in env_fallbacks:
                env_val = _safe_get_secret(env_fallbacks[key], "")
                if env_val:
                    values[key] = env_val

        # Never return raw api_key; a boolean presence marker marks is_set=True in the UI.
        if bool(merged.get("api_key")) or bool(_safe_get_secret("MEM0_API_KEY", "")):
            values["api_key"] = True

        placeholders: dict[str, str] = {
            "user_id": _DEFAULT_USER_ID,
            "agent_id": _DEFAULT_AGENT_ID,
            "agent_scope": _DEFAULT_AGENT_SCOPE,
            "agent_boost": str(_DEFAULT_AGENT_BOOST),
            "sync_max_chars": str(infer_default_sync_max_chars(merged)),
            "sync_allowed_contexts": json.dumps(sorted(_DEFAULT_SYNC_ALLOWED_CONTEXTS)),
            "sync_dedup_threshold": str(_DEFAULT_SYNC_DEDUP_THRESHOLD),
            "pre_compress_max_messages": str(_DEFAULT_PRE_COMPRESS_MAX_MESSAGES),
            "pre_compress_max_chars": str(_DEFAULT_PRE_COMPRESS_MAX_CHARS),
            "prefetch_top_k": str(_DEFAULT_PREFETCH_TOP_K),
            "prefetch_max_chars": str(_PREFETCH_MAX_CHARS),
            "prefetch_min_score": str(_DEFAULT_PREFETCH_MIN_SCORE),
            "prefetch_max_tokens": str(_DEFAULT_PREFETCH_MAX_TOKENS),
            "prefetch_low_context_tokens": str(_DEFAULT_PREFETCH_LOW_CONTEXT_TOKENS),
            "prefetch_skip_tokens": str(_DEFAULT_PREFETCH_SKIP_TOKENS),
            "add_dedup_threshold": str(_DEFAULT_ADD_DEDUP_THRESHOLD),
            "workspace_boost": str(_DEFAULT_WORKSPACE_BOOST),
        }
        return {"values": values, "placeholders": placeholders}

    def write_config_fields(self, values: dict[str, Any], hermes_home: str) -> None:
        """Validate and merge-write declared config fields into $HERMES_HOME/hermes-mem0.json."""
        if not isinstance(values, dict):
            raise ValueError("Config values must be a mapping")
        home = Path(hermes_home)
        config_path = home / "hermes-mem0.json"
        legacy_path = home / "mem0.json"
        existing_exists = config_path.exists()
        existing = _read_json_dict_strict(config_path)
        legacy = read_json_or_empty(legacy_path)
        base_oss = existing.get("oss") if isinstance(existing.get("oss"), dict) else legacy.get("oss")

        updates: dict[str, Any] = {}
        removals: set[str] = set()
        for key, raw in values.items():
            if key not in _DECLARED_CONFIG_KEYS:
                raise ValueError(f"Unknown config field: {key!r}")
            if key == "api_key":
                if raw is not None and not isinstance(raw, str):
                    raise ValueError("Invalid value for 'api_key': must be a string")
                # Core persists api_key to .env under MEM0_API_KEY; never write plaintext to JSON.
                removals.add("api_key")
                continue
            if raw is None:
                removals.add(key)
                continue
            if key == "mode":
                if not isinstance(raw, str) or raw.strip() not in _VALID_MODES:
                    raise ValueError(f"Invalid value for 'mode': must be one of {sorted(_VALID_MODES)}")
                updates[key] = raw.strip()
            elif key == "agent_scope":
                if not isinstance(raw, str) or raw.strip().lower() not in _VALID_AGENT_SCOPES:
                    raise ValueError(f"Invalid value for 'agent_scope': must be one of {sorted(_VALID_AGENT_SCOPES)}")
                updates[key] = raw.strip().lower()
            elif key in _TEXT_CONFIG_KEYS:
                if not isinstance(raw, str):
                    raise ValueError(f"Invalid text value for '{key}'")
                stripped = raw.strip()
                if not stripped:
                    removals.add(key)
                else:
                    updates[key] = stripped
            elif key in _BOOL_CONFIG_KEYS:
                updates[key] = _validate_bool_field(key, raw)
            elif key in _INT_CONFIG_BOUNDS:
                min_v, max_v = _INT_CONFIG_BOUNDS[key]
                updates[key] = _validate_int_field(key, raw, min_v, max_v)
            elif key in _FLOAT_CONFIG_BOUNDS:
                min_v, max_v = _FLOAT_CONFIG_BOUNDS[key]
                updates[key] = _validate_float_field(key, raw, min_v, max_v)
            elif key == "oss":
                updates[key] = _validate_oss_field(raw, base_oss)
            elif key == "sync_allowed_contexts":
                updates[key] = _validate_allowed_contexts_field(raw)

        # Preserve legacy oss config when bootstrapping hermes-mem0.json on a partial save.
        if not existing_exists and "oss" not in values and "oss" not in existing:
            legacy_oss = legacy.get("oss")
            if isinstance(legacy_oss, dict) and legacy_oss:
                existing["oss"] = legacy_oss

        for key in removals:
            existing.pop(key, None)
        existing.update(updates)

        home.mkdir(parents=True, exist_ok=True)
        atomic_json_write(config_path, existing, mode=0o600)

    def get_config_schema(self):
        cfg = _load_config()
        api_key_required = cfg.get("mode", "platform") != "oss" and not cfg.get("host")
        return [
            {"key": "api_key", "description": "Mem0 Platform API key", "secret": True, "required": api_key_required, "env_var": "MEM0_API_KEY", "url": "https://app.mem0.ai"},
            {"key": "host", "description": "Self-hosted Mem0 server URL (leave blank for cloud)", "required": False, "env_var": "MEM0_HOST"},
            {"key": "user_id", "description": "User identifier", "default": "hermes-user"},
            {"key": "agent_id", "description": "Agent identifier", "default": "hermes"},
            {"key": "rerank", "description": "Enable reranking for recall", "default": "false", "choices": ["true", "false"]},
        ]

    def post_setup(self, hermes_home: str, config: dict) -> None:
        from ._setup import post_setup
        post_setup(hermes_home, config)

    def _oss_hint(self, template: str, default: str = "vector store") -> str:
        """OSS-only hint; ``{vs}`` is the configured vector-store provider. "" in other modes."""
        return template.format(vs=self._config.get("oss", {}).get("vector_store", {}).get("provider", default)) if self._mode == "oss" else ""

    def _create_backend(self):
        # Lazy-install the mem0 SDK before the backend imports it (honors security.allow_lazy_installs);
        # on failure the backend import raises the canonical error, captured below.
        with suppress(Exception):
            pass  # dependencies come from pyproject.toml (installed by Hermes on install/enable/update)
        try:
            from . import _backend
            if self._mode == "oss":
                return _backend.OSSBackend(self._config.get("oss", {}))
            return _backend.SelfHostedBackend(self._api_key, self._host) if self._host else _backend.PlatformBackend(self._api_key)
        except Exception as e:
            logger.error("Mem0 backend failed to initialize (%s mode): %s", self._mode, e)
            self._init_error = str(e)
            return None

    def _is_breaker_open(self) -> bool:
        """True while the breaker is tripped; an expired cooldown resets the failure count."""
        with self._breaker_lock:
            if self._consecutive_failures >= _BREAKER_THRESHOLD and time.monotonic() < self._breaker_open_until:
                return True
            if self._consecutive_failures >= _BREAKER_THRESHOLD:
                self._consecutive_failures = 0
            return False

    def _format_error(self, prefix: str, exc: Exception) -> str:
        msg = f"{prefix}: {exc}"
        if any(s in str(exc).lower() for s in ("connection", "refused", "timeout")):
            msg += self._oss_hint(" (check that {vs} is running)")
        return msg

    def _emit_notice(self, text: str, *, level: str = "warn", key: str = "hermes-mem0:breaker-open") -> None:
        """Emit a Hermes 1.0+ AgentNotice if notice_callback is available; no-op otherwise."""
        cb = self._notice_callback
        if cb is None:
            return
        with suppress(Exception):
            from agent.credits_tracker import AgentNotice

            notice = AgentNotice(text=text, level=level, kind="sticky", key=key, id=key)
            cb(notice)

    def _record_success(self):
        with self._breaker_lock:
            self._consecutive_failures = 0
            self._breaker_notice_sent = False

    def _record_failure(self):
        should_notify = False
        with self._breaker_lock:
            self._consecutive_failures = count = self._consecutive_failures + 1
            if count >= _BREAKER_THRESHOLD:
                self._breaker_open_until = time.monotonic() + _BREAKER_COOLDOWN_SECS
                if not self._breaker_notice_sent:
                    self._breaker_notice_sent = True
                    should_notify = True
        if count >= _BREAKER_THRESHOLD:
            hint = self._oss_hint(" Check that your {vs} vector store is running and reachable.", "unknown")
            logger.warning("Mem0 circuit breaker tripped after %d consecutive failures. Pausing API calls for %ds.%s", count, _BREAKER_COOLDOWN_SECS, hint)
            if should_notify:
                self._emit_notice(
                    f"Mem0 memory degraded: circuit breaker open after {count} consecutive failures "
                    f"(pausing calls for {_BREAKER_COOLDOWN_SECS}s).{hint}",
                    level="warn",
                    key="hermes-mem0:breaker-open",
                )

    def _try(self, call, log, msg: str):
        """Background-path wrapper: run ``call`` under the breaker; on error log ``msg`` and return None."""
        try:
            result = call()
        except Exception as e:
            self._record_failure()
            log(msg, e)
            return None
        self._record_success()
        return result

    def initialize(self, session_id: str, **kwargs) -> None:
        self._config = cfg = _load_config()
        self._mode, self._api_key, self._host = cfg.get("mode", "platform"), cfg.get("api_key", ""), cfg.get("host", "")
        # agent_id precedence: explicit non-default config > kwargs agent_identity > profile dir name > _DEFAULT_AGENT_ID.
        configured_agent = cfg.get("agent_id")
        configured_agent_str = configured_agent.strip() if isinstance(configured_agent, str) else ""
        explicit_agent = configured_agent_str if (configured_agent_str and configured_agent_str != _DEFAULT_AGENT_ID) else ""
        raw_identity = kwargs.get("agent_identity")
        kw_identity = raw_identity.strip() if isinstance(raw_identity, str) else ""
        profile_agent = _profile_name_from_home(kwargs.get("hermes_home"))
        self._agent_id = explicit_agent or kw_identity or profile_agent or _DEFAULT_AGENT_ID
        # user_id precedence: operator-configured (env/mem0.json) > gateway-native id (kwargs) > _DEFAULT_USER_ID.
        # The literal placeholder counts as unset so wizard users still get gateway-native ids.
        configured = cfg.get("user_id")
        self._user_id = (None if configured == _DEFAULT_USER_ID else configured) or kwargs.get("user_id") or _DEFAULT_USER_ID
        # Persisted rerank preference: default for mem0_search when the model omits ``rerank``. Platform-only.
        self._rerank_default = _parse_bool(cfg, "rerank", False)
        self._channel = kwargs.get("platform") or "cli"
        self._agent_context = str(kwargs.get("agent_context") or "primary").strip().lower()
        self._agent_scope = _parse_agent_scope(cfg, "agent_scope", _DEFAULT_AGENT_SCOPE)
        self._agent_boost = _parse_float(cfg, "agent_boost", _DEFAULT_AGENT_BOOST, min_val=1.0)
        self._workspace = normalize_workspace(kwargs.get("agent_workspace"))
        cb = kwargs.get("notice_callback")
        self._notice_callback = cb if callable(cb) else None
        self._breaker_notice_sent = False

        default_sync_max = infer_default_sync_max_chars(cfg)
        self._sync_max_chars = _parse_int(cfg, "sync_max_chars", default_sync_max)
        self._sync_enabled = _parse_bool(cfg, "sync_enabled", True)
        self._sync_allowed_contexts = _parse_allowed_contexts(cfg, "sync_allowed_contexts", _DEFAULT_SYNC_ALLOWED_CONTEXTS)
        self._sync_filter_enabled = _parse_bool(cfg, "sync_filter_enabled", True)
        self._sync_skip_bot_turns = _parse_bool(cfg, "sync_skip_bot_turns", True)
        self._sync_dedup_threshold = _parse_float(cfg, "sync_dedup_threshold", _DEFAULT_SYNC_DEDUP_THRESHOLD, min_val=0.0, max_val=1.0)
        with self._turn_state_lock:
            self._turn_author_is_bot = False

        self._prefetch_max_chars = _parse_int(cfg, "prefetch_max_chars", _PREFETCH_MAX_CHARS)
        self._prefetch_top_k = _parse_int(cfg, "prefetch_top_k", _DEFAULT_PREFETCH_TOP_K, min_val=1, max_val=50)
        self._prefetch_min_score = _parse_float(cfg, "prefetch_min_score", _DEFAULT_PREFETCH_MIN_SCORE, min_val=0.0, max_val=1.0)
        self._prefetch_max_tokens = _parse_int(cfg, "prefetch_max_tokens", _DEFAULT_PREFETCH_MAX_TOKENS)
        self._prefetch_low_context_tokens = _parse_int(cfg, "prefetch_low_context_tokens", _DEFAULT_PREFETCH_LOW_CONTEXT_TOKENS, min_val=0)
        self._prefetch_skip_tokens = _parse_int(cfg, "prefetch_skip_tokens", _DEFAULT_PREFETCH_SKIP_TOKENS, min_val=0)

        self._pre_compress_enabled = _parse_bool(cfg, "pre_compress_enabled", True)
        self._pre_compress_max_messages = _parse_int(cfg, "pre_compress_max_messages", _DEFAULT_PRE_COMPRESS_MAX_MESSAGES, min_val=1)
        self._pre_compress_max_chars = _parse_int(cfg, "pre_compress_max_chars", _DEFAULT_PRE_COMPRESS_MAX_CHARS, min_val=1)
        self._add_dedup_threshold = _parse_float(cfg, "add_dedup_threshold", _DEFAULT_ADD_DEDUP_THRESHOLD, min_val=0.0, max_val=1.0)
        self._workspace_boost = _parse_float(cfg, "workspace_boost", _DEFAULT_WORKSPACE_BOOST, min_val=1.0)
        self._hybrid_search = _parse_bool(cfg, "hybrid_search", False)

        self._backend = self._create_backend()
        if self._backend and not self._atexit_registered:
            atexit.register(self.shutdown)
            self._atexit_registered = True

    def _matches_current_agent(self, item: dict) -> bool:
        """True when ``item`` belongs to ``self._agent_id`` (top-level or metadata)."""
        if not isinstance(item, dict) or not self._agent_id:
            return False
        if item.get("agent_id") == self._agent_id:
            return True
        meta = item.get("metadata")
        return isinstance(meta, dict) and meta.get("agent_id") == self._agent_id

    def _search(self, query: str, top_k: int = 10, rerank: bool = False, backend=None) -> list:
        # Scoped to user_id at the backend; agent_scope ("strict"|"boost"|"global") controls
        # per-agent filtering/ranking so cross-agent recall remains configurable without re-indexing.
        strict = self._agent_scope == "strict"
        candidate_k = max(top_k * 3, 30) if strict else top_k
        results = (backend or self._backend).search(
            query,
            filters={"user_id": self._user_id},
            top_k=candidate_k,
            rerank=rerank,
            hybrid=self._hybrid_search,
        )
        if strict and isinstance(results, list):
            return [r for r in results if self._matches_current_agent(r)][:top_k]
        return results

    def _add(self, messages: list, infer: bool, extra_metadata: dict[str, Any] | None = None):
        metadata = {"channel": self._channel} if self._channel else {}
        if self._agent_id:
            metadata["agent_id"] = self._agent_id
        if self._workspace:
            metadata["workspace"] = self._workspace
        if extra_metadata:
            metadata.update(extra_metadata)
        return self._backend.add(messages, user_id=self._user_id, agent_id=self._agent_id, infer=infer, metadata=metadata)

    def _set_sync_status(self, status: str) -> None:
        self._last_sync_status = status
        self._last_sync_ts = datetime.now(timezone.utc).isoformat()

    def system_prompt_block(self) -> str:
        # Mirror _create_backend precedence (oss > host > platform). Rerank is a Mem0 Platform feature only.
        mode_label = "OSS (self-hosted)" if self._mode == "oss" else "self-hosted (HTTP API)" if self._host else "platform (cloud API)"
        rerank_note = " Rerank is available on search." if (self._mode == "platform" and not self._host) else ""
        return f"# Mem0 Memory\nActive. Mode: {mode_label}. User: {self._user_id}.\n{_PROMPT_BODY}{rerank_note}"

    def on_turn_start(self, turn_number: int, message: str, **kwargs) -> None:
        with self._turn_state_lock:
            self._turn_added_texts.clear()
            self._turn_author_is_bot = bool(kwargs.get("author_is_bot", False))
        raw_remaining = kwargs.get("remaining_tokens")
        remaining_tokens = raw_remaining if isinstance(raw_remaining, int) and not isinstance(raw_remaining, bool) else None
        self._start_prefetch(message, remaining_tokens=remaining_tokens)

    def _compute_prefetch_budget(self, remaining_tokens: int | None) -> int | None:
        """Compute the token budget for prefetch.

        Returns ``0`` to skip prefetch, ``None`` for unlimited, or a positive int budget.
        """
        if remaining_tokens is not None:
            if remaining_tokens < self._prefetch_skip_tokens:
                return 0
            if remaining_tokens < self._prefetch_low_context_tokens:
                base = self._prefetch_max_tokens // 2 if self._prefetch_max_tokens > 0 else remaining_tokens // 4
                return max(200, min(base, remaining_tokens // 4))
        return self._prefetch_max_tokens if self._prefetch_max_tokens > 0 else None

    def _rank_results(self, results: list[dict]) -> list[dict]:
        """Sort results descending by workspace- and agent-boosted rank score without mutating dicts."""
        ws_boost = self._workspace_boost if (self._workspace and self._workspace_boost > 1.0) else 1.0
        ag_boost = (
            self._agent_boost
            if (self._agent_scope == "boost" and self._agent_id and self._agent_boost > 1.0)
            else 1.0
        )

        def _sort_key(item: dict) -> tuple[bool, float]:
            raw_score = item.get("score")
            if raw_score is None or isinstance(raw_score, bool):
                return (False, 0.0)
            try:
                score_val = float(raw_score)
            except (ValueError, TypeError):
                return (False, 0.0)
            if not math.isfinite(score_val):
                return (False, 0.0)
            meta = item.get("metadata")
            ws_match = ws_boost > 1.0 and isinstance(meta, dict) and meta.get("workspace") == self._workspace
            ag_match = ag_boost > 1.0 and self._matches_current_agent(item)
            mult = (ws_boost if ws_match else 1.0) * (ag_boost if ag_match else 1.0)
            return (True, score_val * mult)

        return sorted(results, key=_sort_key, reverse=True)

    _rank_with_workspace_boost = _rank_results

    def _format_prefetch_results(self, results: list | None, effective_budget: int | None) -> tuple[str, int]:
        """Filter by min_score on raw score, sort descending with workspace boost, and trim to ``effective_budget`` tokens."""
        if not isinstance(results, (list, tuple)):
            return "", 0
        filtered: list[dict] = []
        for r in results:
            if not isinstance(r, dict):
                continue
            mem = r.get("memory", "")
            if not isinstance(mem, str) or not mem.strip():
                continue
            raw_score = r.get("score")
            if raw_score is not None:
                try:
                    score_val = float(raw_score)
                except (ValueError, TypeError):
                    logger.debug("Mem0 prefetch result has non-numeric score %r; keeping item", raw_score)
                    filtered.append(r)
                    continue
                if score_val < self._prefetch_min_score:
                    continue
                filtered.append(r)
            else:
                logger.debug("Mem0 prefetch result missing score field; keeping item")
                filtered.append(r)

        if not filtered:
            return "", 0

        ranked = self._rank_results(filtered)

        header = "## Mem0 Memory\n"
        if effective_budget is None:
            lines = [f"- {r['memory']}" for r in ranked]
            return header + "\n".join(lines), len(lines)
        if effective_budget <= 0:
            return "", 0
        if estimate_tokens(header) >= effective_budget:
            return "", 0

        selected: list[str] = []
        for r in ranked:
            mem = r["memory"]
            line = f"- {mem}"
            candidate = header + "\n".join(selected + [line])
            if estimate_tokens(candidate) <= effective_budget:
                selected.append(line)
            else:
                if not selected:
                    # First item alone exceeds budget: trim it to fit strictly within effective_budget.
                    lo, hi = 0, len(mem)
                    while lo < hi:
                        mid = (lo + hi + 1) // 2
                        if estimate_tokens(header + f"- {mem[:mid]}") <= effective_budget:
                            lo = mid
                        else:
                            hi = mid - 1
                    if lo > 0:
                        selected.append(f"- {mem[:lo]}")
                break

        if not selected:
            return "", 0
        return header + "\n".join(selected), len(selected)

    def _consume_prefetch_result(self, query: str) -> tuple[str, int] | None:
        """Pop the finished ``(body, count)`` for ``query`` (None if absent or still running)."""
        with self._prefetch_lock:
            if self._prefetch_query != query or not self._prefetch_done:
                return None
            result, count = self._prefetch_result, self._prefetch_count
            self._prefetch_result, self._prefetch_count, self._prefetch_done = "", 0, False
            return result, count

    def _start_prefetch(self, query: str, *, remaining_tokens: int | None = None) -> None:
        backend = self._backend
        if not query or backend is None or self._is_breaker_open():
            return
        effective_budget = self._compute_prefetch_budget(remaining_tokens)
        if effective_budget == 0:
            logger.debug("Skipping Mem0 prefetch: remaining_tokens=%s < skip threshold=%d", remaining_tokens, self._prefetch_skip_tokens)
            with self._prefetch_lock:
                self._prefetch_query = query
                self._prefetch_result = ""
                self._prefetch_count = 0
                self._prefetch_done = True
                self._prefetch_thread = None
            return

        max_chars = getattr(self, "_prefetch_max_chars", _PREFETCH_MAX_CHARS)
        search_query = _truncate_for_sync(query, max_chars) if max_chars > 0 else query

        def _run():
            results = self._try(
                lambda: self._search(search_query, top_k=self._prefetch_top_k, rerank=self._rerank_default, backend=backend),
                logger.debug,
                "Mem0 prefetch failed: %s",
            )
            body, count = self._format_prefetch_results(results, effective_budget)
            with self._prefetch_lock:
                if self._prefetch_query == query:
                    self._prefetch_result, self._prefetch_count, self._prefetch_done = body, count, True

        with self._prefetch_lock:
            if self._prefetch_query == query and (self._prefetch_done or (self._prefetch_thread and self._prefetch_thread.is_alive())):
                return
            self._prefetch_query, self._prefetch_result, self._prefetch_count, self._prefetch_done = query, "", 0, False
            self._prefetch_thread = spawn_context_thread(_run, name="mem0-prefetch")
            self._prefetch_thread.start()

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Recall memories for the CURRENT question with a short hot-path wait."""
        cached = self._consume_prefetch_result(query)
        if cached is None:
            self._start_prefetch(query)
            with self._prefetch_lock:
                thread = self._prefetch_thread if self._prefetch_query == query else None
            if thread:
                thread.join(timeout=_PREFETCH_WAIT_SECS)
            cached = self._consume_prefetch_result(query)

        body, count = cached if cached is not None else ("", 0)
        with self._prefetch_lock:
            self._last_recall_count = count
            self._last_recall_ts = datetime.now(timezone.utc).isoformat()
        return body  # slow backend: skip injection; mem0_search remains the backstop

    def recall_status(self) -> RecallStatus | None:
        """Return deterministic recall indicator for the most recent prefetch turn."""
        with self._prefetch_lock:
            count = self._last_recall_count
        return RecallStatus(provider_label="Mem0", count=count) if count > 0 else None

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: list[dict[str, Any]] | None = None,
        turn_author: dict[str, Any] | None = None,
    ) -> None:
        """Send the turn to Mem0 for server-side fact extraction (non-blocking)."""
        if not getattr(self, "_sync_enabled", True):
            self._set_sync_status("skipped_disabled")
            return
        if self._backend is None:
            self._set_sync_status("skipped_no_backend")
            return
        if self._is_breaker_open():
            self._set_sync_status("skipped_breaker_open")
            return
        if self._agent_context not in self._sync_allowed_contexts:
            logger.debug("Skipping Mem0 sync_turn for disallowed agent_context=%s", self._agent_context)
            self._set_sync_status(f"skipped_context:{self._agent_context}")
            return
        if isinstance(turn_author, dict):
            is_bot = bool(turn_author.get("is_bot"))
        else:
            with self._turn_state_lock:
                is_bot = self._turn_author_is_bot
        if self._sync_skip_bot_turns and is_bot:
            logger.debug("Skipping Mem0 sync_turn (bot turn)")
            self._set_sync_status("skipped_bot_turn")
            return

        user_clean = strip_memory_context(user_content or "")
        assistant_clean = strip_memory_context(assistant_content or "")

        if self._sync_filter_enabled:
            allow, reason = should_sync_turn(user_clean, assistant_clean)
            if not allow:
                logger.debug("Skipping Mem0 sync_turn (%s)", reason)
                self._set_sync_status(f"skipped_{reason}")
                return

        if self._sync_dedup_threshold > 0:
            with self._turn_state_lock:
                added = list(self._turn_added_texts)
            if added and max(text_similarity(user_clean, t) for t in added) >= self._sync_dedup_threshold:
                logger.debug("Skipping Mem0 sync_turn (covered_by_explicit_add)")
                self._set_sync_status("skipped_covered_by_explicit_add")
                return

        u_text = _truncate_for_sync(user_clean, self._sync_max_chars) if self._sync_max_chars > 0 else user_clean
        a_text = _truncate_for_sync(assistant_clean, self._sync_max_chars) if self._sync_max_chars > 0 else assistant_clean

        def _sync():
            if self._backend is not None:
                messages = [
                    {"role": "user", "content": u_text},
                    {"role": "assistant", "content": a_text},
                ]
                res = self._try(lambda: self._add(messages, infer=True), logger.warning, "Mem0 sync failed: %s")
                self._set_sync_status("synced" if res is not None else "failed")

        with self._sync_lock:
            prev = self._sync_thread
        if prev and prev.is_alive():
            prev.join(timeout=5.0)
            if prev.is_alive():
                self._set_sync_status("skipped_busy")
                return
        with self._sync_lock:
            self._sync_thread = spawn_context_thread(_sync, name="mem0-sync")
            self._sync_thread.start()

    def on_pre_compress(
        self,
        messages: list[dict[str, Any]],
        *,
        require_checkpoint: bool = False,
    ) -> str:
        """Persist durable memories before context compression (v2 checkpoint protocol)."""
        cleaned = clean_pre_compress_messages(
            messages,
            max_messages=self._pre_compress_max_messages,
            max_chars=self._pre_compress_max_chars,
        )

        if require_checkpoint:
            if self._backend is None:
                raise RuntimeError("Mem0 backend is not initialized; cannot checkpoint before compression.")
            if self._is_breaker_open():
                raise RuntimeError("Mem0 circuit breaker is open; cannot checkpoint before compression.")
            if not cleaned:
                return ""
            try:
                self._add(cleaned, infer=True, extra_metadata={"source": "pre_compress"})
            except Exception:
                self._record_failure()
                raise
            self._record_success()
            return ""

        if not self._pre_compress_enabled or self._backend is None or self._is_breaker_open() or not cleaned:
            return ""

        def _compress_sync():
            if self._backend is not None:
                self._try(
                    lambda: self._add(cleaned, infer=True, extra_metadata={"source": "pre_compress"}),
                    logger.warning,
                    "Mem0 pre-compress sync failed: %s",
                )

        thread = spawn_context_thread(_compress_sync, name="mem0-pre-compress")
        with self._compress_lock:
            self._compress_threads = [t for t in self._compress_threads if t.is_alive()]
            self._compress_thread = thread
            self._compress_threads.append(thread)
        thread.start()
        return ""

    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        return list(TOOL_SCHEMAS)

    # -- tool handlers: (required params, error label, body, client-error policy) ---
    # Client errors (bad ID / not found) never trip the breaker, except for mem0_add
    # where they count as failures; update/delete answer them with "Memory not found".

    def _tool_search(self, args: dict) -> str:
        top_k = max(1, min(int(args.get("top_k", 10)), 50))
        rerank_raw = args.get("rerank", self._rerank_default)
        rerank = rerank_raw.lower() not in ("false", "0", "no") if isinstance(rerank_raw, str) else bool(rerank_raw)
        results = self._search(args["query"], top_k, rerank)
        if not results:
            return json.dumps({"result": "No relevant memories found."})
        ranked = self._rank_results([r for r in results if isinstance(r, dict)])
        items = [{"id": r.get("id"), "memory": r.get("memory", ""), "score": r.get("score", 0)} for r in ranked]
        return json.dumps({"results": items, "count": len(items)})

    def _tool_add(self, args: dict) -> str:
        content = args["content"]
        infer = _parse_bool_arg(args.get("infer"), False)
        force = _parse_bool_arg(args.get("force"), False)

        if not infer and not force and self._add_dedup_threshold > 0:
            try:
                candidates = self._search(content, top_k=3, rerank=False)
            except Exception as exc:
                logger.warning("Mem0 pre-write dedup search failed; proceeding with add: %s", exc)
            else:
                similar: list[dict[str, Any]] = []
                for r in candidates or []:
                    if not isinstance(r, dict):
                        continue
                    raw_score = r.get("score")
                    if raw_score is None:
                        continue
                    try:
                        score_val = float(raw_score)
                    except (ValueError, TypeError):
                        continue
                    if score_val >= self._add_dedup_threshold:
                        similar.append({
                            "id": r.get("id"),
                            "memory": r.get("memory", ""),
                            "score": score_val,
                        })
                if similar:
                    similar.sort(key=lambda item: item["score"], reverse=True)
                    return json.dumps({
                        "result": (
                            "Skipped: highly similar memory already exists. "
                            "Use mem0_update to revise it in place, or call mem0_add with force=true to store anyway."
                        ),
                        "skipped": True,
                        "similar_memories": similar,
                    })

        result = self._add([{"role": "user", "content": content}], infer=infer)
        with self._turn_state_lock:
            self._turn_added_texts.append(normalize_for_dedup(content))
        event_id = result.get("event_id") if isinstance(result, dict) else None
        # Cloud add is async (server-side extraction); OSS and self-hosted store synchronously.
        msg = "Fact stored." if (self._mode == "oss" or self._host) else "Fact queued for storage."
        return json.dumps({"result": msg, "event_id": event_id})

    def _ensure_owns_memory(self, memory_id: str) -> None:
        """Reject a mutation on a memory that doesn't belong to the caller's user_id."""
        memory = self._backend.get(memory_id)
        if not memory:
            raise ValueError(f"Memory not found: {memory_id}")
        owner = memory.get("user_id") if isinstance(memory, dict) else None
        if owner and owner != self._user_id:
            raise PermissionError(f"Memory {memory_id} does not belong to this user.")

    def _tool_update(self, args: dict) -> str:
        self._ensure_owns_memory(args["memory_id"])
        return json.dumps(self._backend.update(args["memory_id"], args["text"]))

    def _tool_delete(self, args: dict) -> str:
        self._ensure_owns_memory(args["memory_id"])
        return json.dumps(self._backend.delete(args["memory_id"]))

    def _tool_list(self, args: dict) -> str:
        limit = max(1, min(_parse_int_arg(args.get("limit"), 20), 100))
        offset = _parse_int_arg(args.get("offset"), 0)
        res = self._backend.list_memories(user_id=self._user_id, limit=limit, offset=offset)
        raw_items = res.get("results", []) if isinstance(res, dict) else []
        total = res.get("total") if isinstance(res, dict) else None
        items = [
            {
                "id": r.get("id"),
                "memory": r.get("memory", ""),
                "created_at": r.get("created_at"),
                "updated_at": r.get("updated_at"),
                "metadata": r.get("metadata") if isinstance(r.get("metadata"), dict) else {},
            }
            for r in raw_items
            if isinstance(r, dict)
        ]
        return json.dumps({"results": items, "count": len(items), "offset": offset, "total": total})

    def _known_secrets(self) -> tuple[str, ...]:
        secrets: list[str] = []
        if self._api_key:
            secrets.append(self._api_key)
        if isinstance(self._config, dict):
            cfg_key = self._config.get("api_key")
            if isinstance(cfg_key, str) and cfg_key:
                secrets.append(cfg_key)
            secrets.extend(_extract_oss_secrets(self._config.get("oss", {})))
        return tuple(dict.fromkeys(s for s in secrets if len(s) >= 4))

    def _breaker_snapshot(self) -> dict[str, Any]:
        with self._breaker_lock:
            failures = self._consecutive_failures
            now = time.monotonic()
            if failures >= _BREAKER_THRESHOLD and now < self._breaker_open_until:
                state = "open"
                cooldown = round(self._breaker_open_until - now, 1)
            else:
                state = "closed"
                cooldown = 0
        return {
            "state": state,
            "consecutive_failures": failures,
            "cooldown_remaining_secs": cooldown,
        }

    def _tool_status(self, args: dict | None = None) -> str:
        mode_val = "oss" if self._mode == "oss" else "self-hosted" if self._host else "platform"
        breaker = self._breaker_snapshot()
        with self._prefetch_lock:
            last_recall_count = self._last_recall_count
            last_recall_ts = self._last_recall_ts

        secrets = self._known_secrets()
        configured_collection = (
            self._config.get("oss", {}).get("vector_store", {}).get("config", {}).get("collection_name")
            if isinstance(self._config, dict) and self._mode == "oss"
            else None
        )

        backend_ok = False
        collection = configured_collection
        total_memories: int | None = None
        error: str | None = None

        if self._backend is None:
            raw_err = getattr(self, "_init_error", None) or "Mem0 backend not initialized"
            error = _sanitize_error(raw_err, secrets=secrets)
        else:
            try:
                stats = self._backend.health_stats(user_id=self._user_id)
                if isinstance(stats, dict):
                    backend_ok = bool(stats.get("backend_ok", False))
                    if stats.get("collection") is not None:
                        collection = stats.get("collection")
                    total_memories = stats.get("total_memories")
                    if stats.get("error"):
                        error = _sanitize_error(stats["error"], secrets=secrets)
                else:
                    backend_ok = True
            except Exception as exc:
                backend_ok = False
                error = _sanitize_error(exc, secrets=secrets)

        payload: dict[str, Any] = {
            "mode": mode_val,
            "user_id": self._user_id,
            "agent_id": self._agent_id,
            "agent_context": self._agent_context,
            "agent_scope": self._agent_scope,
            "agent_boost": self._agent_boost,
            "workspace": self._workspace,
            "hybrid_search": bool(self._hybrid_search),
            "backend_ok": backend_ok,
            "collection": collection,
            "total_memories": total_memories,
            "breaker": breaker,
            "sync_enabled": bool(self._sync_enabled),
            "sync_skip_bot_turns": bool(self._sync_skip_bot_turns),
            "pre_compress_enabled": bool(self._pre_compress_enabled),
            "last_recall": {"count": last_recall_count, "timestamp": last_recall_ts},
            "last_sync": {"status": self._last_sync_status, "timestamp": self._last_sync_ts},
        }
        if error:
            payload["error"] = error
        return json.dumps(payload)

    _TOOL_HANDLERS = {
        "mem0_search": (("query",), "Search failed", _tool_search, "skip"),
        "mem0_add": (("content",), "Failed to store", _tool_add, "count"),
        "mem0_update": (("memory_id", "text"), "Update failed", _tool_update, "not_found"),
        "mem0_delete": (("memory_id",), "Delete failed", _tool_delete, "not_found"),
        "mem0_list": ((), "List failed", _tool_list, "skip"),
    }

    def handle_tool_call(self, tool_name: str, args: dict, **kwargs) -> str:
        if tool_name == "mem0_status":
            if args is not None and not isinstance(args, dict):
                return tool_error("Tool arguments must be an object")
            return self._tool_status(args)
        if self._backend is None:
            err = getattr(self, "_init_error", "unknown error")
            return json.dumps({"error": f"Mem0 backend not initialized: {err}.{self._oss_hint(' Check that {vs} is running and reachable.')}"})
        if self._is_breaker_open():
            return json.dumps({"error": f"Mem0 temporarily unavailable (multiple consecutive failures). Will retry automatically.{self._oss_hint(' Check that your {vs} is running.')}"})
        if tool_name not in self._TOOL_HANDLERS:
            return tool_error(f"Unknown tool: {tool_name}")
        required, label, body, on_client_error = self._TOOL_HANDLERS[tool_name]
        if not isinstance(args, dict):
            return tool_error("Tool arguments must be an object")
        if missing := next((k for k in required if not isinstance(args.get(k), str) or not args[k].strip()), None):
            return tool_error(f"Missing or invalid required parameter: {missing}")
        if tool_name == "mem0_search":
            try:
                int(args.get("top_k", 10))
            except (TypeError, ValueError, OverflowError):
                return tool_error("top_k must be an integer")
        if tool_name == "mem0_list":
            try:
                _parse_int_arg(args.get("limit"), 20)
            except (TypeError, ValueError, OverflowError):
                return tool_error("limit must be an integer")
            try:
                offset_val = _parse_int_arg(args.get("offset"), 0)
            except (TypeError, ValueError, OverflowError):
                return tool_error("offset must be an integer")
            if offset_val < 0:
                return tool_error("offset must be >= 0")
        try:
            result = body(self, args)
        except PermissionError as e:
            return tool_error(str(e))
        except Exception as e:
            client = _is_client_error(e)
            if client and on_client_error == "not_found":
                return tool_error(f"Memory not found: {args['memory_id']}")
            if not client or on_client_error == "count":
                self._record_failure()
            return tool_error(self._format_error(label, e))
        self._record_success()
        return result

    def _shutdown_backend(self):
        with suppress(Exception):
            if self._backend:
                self._backend.close()
                self._backend = None

    def shutdown(self) -> None:
        with self._compress_lock:
            compress_threads = list(self._compress_threads)
            if self._compress_thread and self._compress_thread not in compress_threads:
                compress_threads.append(self._compress_thread)
            self._compress_threads.clear()
        for t in (self._prefetch_thread, self._sync_thread, *compress_threads):
            if t and t.is_alive():
                # Extraction can outlast five seconds. Closing storage underneath it
                # loses the turn; let the backend's network timeouts bound the drain.
                t.join()
        self._shutdown_backend()


def register(ctx) -> None:
    """Register Mem0 as a memory provider plugin."""
    ctx.register_memory_provider(Mem0MemoryProvider())


# ---- BEGIN PLUGIN-COMPAT (revert-scheduled; see COMPAT_MANIFEST.md) ----
# Names external plugins imported from this module before the Sep 2026 decomposition.
# Internal code MUST NOT use these (scripts/check_compat_pointers.py fails CI if it does).
# The whole block is removed by reverting the commit that added it.

ADD_SCHEMA = {
    "name": "mem0_add",
    "description": (
        "Store a durable fact about the user, verbatim (no LLM extraction). "
        "Call this the moment the user states a lasting preference, correction, "
        "decision, or personal detail worth recalling on future turns — don't "
        "wait to be asked to remember. Skip transient chit-chat and facts you've "
        "already stored."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "content": {"type": "string", "description": "The fact to store."},
        },
        "required": ["content"],
    },
}

DELETE_SCHEMA = {
    "name": "mem0_delete",
    "description": (
        "Delete a memory by its ID (take the ID from a mem0_search "
        "result). Use when a stored fact is obsolete or the user asks you to "
        "forget it; prefer mem0_update if the fact merely changed."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "memory_id": {"type": "string", "description": "Memory UUID to delete."},
        },
        "required": ["memory_id"],
    },
}

SEARCH_SCHEMA = {
    "name": "mem0_search",
    "description": (
        "Search the user's memories by meaning; returns facts ranked by "
        "relevance. Use this before answering any question that may depend on "
        "what you know about the user (preferences, facts, history, people, "
        "projects, past decisions). For multi-part or multi-hop questions, "
        "call it several times — vary the wording and run follow-up searches "
        "on what earlier results reveal; one search is rarely enough."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to search for."},
            "top_k": {"type": "integer", "description": "Max results (default: 10, max: 50)."},
            "rerank": {"type": "boolean", "description": "Rerank results for relevance (default: false, platform mode only)."},
        },
        "required": ["query"],
    },
}

UPDATE_SCHEMA = {
    "name": "mem0_update",
    "description": (
        "Replace the text of an existing memory by its ID (take the ID from a "
        "mem0_search result). Use when a stored fact has changed "
        "or was wrong — correct it in place instead of adding a duplicate."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "memory_id": {"type": "string", "description": "Memory UUID to update."},
            "text": {"type": "string", "description": "New text content."},
        },
        "required": ["memory_id", "text"],
    },
}
# ---- END PLUGIN-COMPAT ----
