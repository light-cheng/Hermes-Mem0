"""Pure filtering, normalization, token-estimation, and dedup helpers for Hermes-Mem0."""

from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path
from typing import Any

# Known 512-token small embedding models that require aggressive truncation (450 chars).
_SMALL_EMBEDDER_PATTERNS = (
    "bge-small",
    "bge-base",
    "minilm",
    "e5-small",
)

DEFAULT_SYNC_MAX_CHARS_SMALL = 450
DEFAULT_SYNC_MAX_CHARS_MODERN = 3000

_MEMORY_CONTEXT_RE = re.compile(
    r"<memory-context\b[^>]*>.*?</memory-context>",
    re.IGNORECASE | re.DOTALL,
)

_FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)

# Fallback matching agent.memory_provider.TRIVIAL_PROMPT_RE when host module is stubbed.
_FALLBACK_TRIVIAL_PROMPT_RE = re.compile(
    r"^(yes|no|ok|okay|sure|thanks|thank you|y|n|yep|nope|yeah|nah|"
    r"hi|hey|hello|yo|sup|"
    r"continue|go ahead|do it|proceed|got it|cool|nice|great|done|next|lgtm|k)"
    r'[\s!?.:;,"\'~\u2018\u2019\u201c\u201d\u2014\u2013\u2026()\[\]{}<>*&^%$#@!+=`\u00a0]*$',
    re.IGNORECASE,
)

# Extended Chinese / bilingual short acknowledgements and greetings.
_TRIVIAL_ACK_ZH_RE = re.compile(
    r"^[\s!?.:;,\"'~。！？，、；：（）【】《》“”‘’…·]*"
    r"(好的|好哒|好滴|好呀|好吧|好嘞|好|收到|明白|明白了|行|行吧|嗯|嗯嗯|可以|"
    r"谢谢|谢谢你|感谢|多谢|继续|继续吧|没问题|了解|了解了|知道了|知道|辛苦了|辛苦|"
    r"不错|太棒了|棒|赞|你好|您好|早安|晚安|拜拜|再见|"
    r"ok|okay|ok了|got it|thx|ty|roger|ack|copy|copy that|sounds good|np|no problem|all good|makes sense)"
    r"(?:吧|啊|呀|呢|啦|了|哈|哦|噢|嘛)?"
    r"[\s!?.:;,\"'~。！？，、；：（）【】《》“”‘’…·👍👌🙏✅]*$",
    re.IGNORECASE,
)

# Strip whitespace and punctuation (keeps letters, CJK ideographs, digits).
_NON_CONTENT_RE = re.compile(r"[\s\W_]+", re.UNICODE)

# Proper-looking ASCII tokens: acronyms (API, SQL, UV, K8S) or CamelCase (PostgreSQL, MacBook).
# Use ASCII letter boundaries so tokens adjacent to CJK characters (e.g. "我用UV") still match.
_PROPER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z])(?:[A-Z]{2,}[A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)(?![A-Za-z])"
)

# Lines that look like shell commands, stack traces, or structured log lines.
_COMMAND_OR_LOG_LINE_RE = re.compile(
    r"^\s*(?:"
    r"[$%#>]\s+\S+|"
    r"Traceback \(most recent call last\):|"
    r'File ".*", line \d+.*|'
    r"[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Warning):\s*.*|"
    r"\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}.*|"
    r"(?:INFO|DEBUG|WARN|WARNING|ERROR|CRITICAL|FATAL)\b[:\s\[\-].*|"
    r"at\s+\S+\s*\(.*:\d+.*\)|"
    r"\+\s+\S+|"
    r"(?:git|pip|uv|npm|pnpm|yarn|pytest|python|python3|curl|docker|kubectl|cd|ls|cat|grep|rg|sed|awk|chmod|chown|sudo|brew|cargo|go|make)\s+.*"
    r")$",
    re.IGNORECASE,
)


def _is_host_trivial_prompt(text: str) -> bool:
    """Delegate to ``agent.memory_provider.is_trivial_prompt`` when available."""
    try:
        from agent.memory_provider import is_trivial_prompt  # type: ignore[import-not-found]
        return bool(is_trivial_prompt(text))
    except (ImportError, AttributeError):
        stripped = (text or "").strip()
        if not stripped or stripped.startswith("/"):
            return True
        return bool(_FALLBACK_TRIVIAL_PROMPT_RE.match(stripped))


def infer_default_sync_max_chars(config: dict[str, Any] | None) -> int:
    """Infer default ``sync_max_chars`` based on the configured embedder model.

    Returns 450 for known 512-token small embedders (``bge-small``, ``bge-base``,
    ``minilm``, ``e5-small``), and 3000 for modern long-context embedders as well
    as platform / self-hosted modes.
    """
    if not isinstance(config, dict):
        return DEFAULT_SYNC_MAX_CHARS_MODERN
    mode = str(config.get("mode") or "platform").strip().lower()
    if mode != "oss":
        return DEFAULT_SYNC_MAX_CHARS_MODERN
    oss = config.get("oss")
    if not isinstance(oss, dict):
        return DEFAULT_SYNC_MAX_CHARS_MODERN
    embedder = oss.get("embedder")
    if not isinstance(embedder, dict):
        return DEFAULT_SYNC_MAX_CHARS_MODERN
    emb_cfg = embedder.get("config")
    model = str(emb_cfg.get("model") or "").strip().lower() if isinstance(emb_cfg, dict) else ""
    if model and any(pat in model for pat in _SMALL_EMBEDDER_PATTERNS):
        return DEFAULT_SYNC_MAX_CHARS_SMALL
    return DEFAULT_SYNC_MAX_CHARS_MODERN


def strip_memory_context(text: str) -> str:
    """Defensively strip ``<memory-context>...</memory-context>`` blocks."""
    if not isinstance(text, str) or not text:
        return ""
    cleaned = _MEMORY_CONTEXT_RE.sub("", text)
    return cleaned.strip()


def _is_trivial_ack_zh(text: str) -> bool:
    return bool(_TRIVIAL_ACK_ZH_RE.match(text.strip()))


def _looks_like_code_or_log_only(text: str) -> bool:
    """Return True if *text* has < 10 chars of natural language outside code/logs/commands."""
    if "```" in text:
        outside = _FENCED_CODE_RE.sub("", text)
        nl_chars = _NON_CONTENT_RE.sub("", outside)
        if len(nl_chars) < 10:
            return True

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    non_log_lines = [ln for ln in lines if not _COMMAND_OR_LOG_LINE_RE.match(ln)]
    if len(non_log_lines) < len(lines):
        remaining_nl = _NON_CONTENT_RE.sub("", " ".join(non_log_lines))
        if len(remaining_nl) < 10:
            return True
    return False


def should_sync_turn(user_content: str, assistant_content: str) -> tuple[bool, str]:
    """Decide whether a turn is worth sending to Mem0 fact extraction.

    Returns ``(should_sync, reason)``.
    """
    user_clean = strip_memory_context(user_content or "")

    if _is_host_trivial_prompt(user_clean):
        return False, "trivial_prompt"

    if _is_trivial_ack_zh(user_clean):
        return False, "trivial_ack_zh"

    compact = _NON_CONTENT_RE.sub("", user_clean)
    has_digit = any(ch.isdigit() for ch in user_clean)
    has_proper = bool(_PROPER_TOKEN_RE.search(user_clean))
    if len(compact) < 6 and not has_digit and not has_proper:
        return False, "too_short"

    if _looks_like_code_or_log_only(user_clean):
        return False, "code_or_log_only"

    return True, "ok"


def normalize_for_dedup(text: str) -> str:
    """Normalize text for similarity comparison (NFC, lowercase, strip punct/space)."""
    if not isinstance(text, str) or not text:
        return ""
    nfc = unicodedata.normalize("NFC", text).strip().lower()
    return _NON_CONTENT_RE.sub("", nfc)


def text_similarity(a: str, b: str) -> float:
    """Compute similarity in ``[0.0, 1.0]`` via substring containment or bigram Jaccard."""
    na = normalize_for_dedup(a)
    nb = normalize_for_dedup(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if min(len(na), len(nb)) >= 4 and (na in nb or nb in na):
        return 1.0
    ba = {na[i : i + 2] for i in range(len(na) - 1)} if len(na) >= 2 else {na}
    bb = {nb[i : i + 2] for i in range(len(nb) - 1)} if len(nb) >= 2 else {nb}
    union = ba | bb
    if not union:
        return 0.0
    return len(ba & bb) / len(union)


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0x3000 <= code <= 0x303F
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
        or 0xFF00 <= code <= 0xFFEF
    )


def estimate_tokens(text: str) -> int:
    """Zero-dependency token estimator: ``ceil(cjk * 1.5 + non_cjk / 4)``."""
    if not isinstance(text, str) or not text:
        return 0
    cjk_chars = sum(1 for ch in text if _is_cjk_char(ch))
    non_cjk_chars = len(text) - cjk_chars
    return math.ceil(cjk_chars * 1.5 + non_cjk_chars / 4)


def _extract_message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
        return "\n".join(parts)
    return ""


def clean_pre_compress_messages(
    messages: list[dict[str, Any]],
    max_messages: int = 40,
    max_chars: int = 12000,
) -> list[dict[str, str]]:
    """Filter and trim messages prior to ``on_pre_compress`` extraction.

    Keeps only ``user`` and ``assistant`` turns with non-empty text, strips
    ``<memory-context>`` blocks, drops standalone trivial user turns, and keeps
    the most recent messages within ``max_messages`` and ``max_chars`` in
    chronological order.
    """
    if not isinstance(messages, list):
        return []

    cleaned: list[dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        text = strip_memory_context(_extract_message_text(msg.get("content")))
        if not text:
            continue
        if role == "user" and (_is_host_trivial_prompt(text) or _is_trivial_ack_zh(text)):
            continue
        cleaned.append({"role": role, "content": text})

    if not cleaned:
        return []

    if max_messages > 0 and len(cleaned) > max_messages:
        cleaned = cleaned[-max_messages:]

    if max_chars > 0:
        kept_rev: list[dict[str, str]] = []
        total = 0
        for msg in reversed(cleaned):
            length = len(msg["content"])
            if total + length <= max_chars:
                kept_rev.append(msg)
                total += length
            elif not kept_rev:
                # Single most recent message exceeds max_chars: keep a truncated slice.
                kept_rev.append({"role": msg["role"], "content": msg["content"][:max_chars]})
                break
            else:
                break
        kept_rev.reverse()
        return kept_rev

    return cleaned


def normalize_workspace(path_str: str | None) -> str:
    """Normalize ``agent_workspace`` to a short lowercase identifier.

    Returns the git repository root directory name if inside a git repo,
    otherwise the path basename. Returns ``""`` for None/empty/home/root.
    """
    if not isinstance(path_str, str) or not path_str.strip():
        return ""
    try:
        path = Path(path_str).expanduser().resolve()
        home = Path.home().resolve()
    except (OSError, RuntimeError):
        return ""

    root = Path(path.anchor)
    if path == home or path == root:
        return ""

    chosen_name = path.name
    for candidate in (path, *path.parents):
        if candidate == home or candidate == root:
            break
        try:
            if (candidate / ".git").exists():
                chosen_name = candidate.name
                break
        except OSError:
            break

    return chosen_name.strip().lower()[:64]
