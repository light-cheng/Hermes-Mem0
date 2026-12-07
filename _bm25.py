"""Zero-dependency BM25+ lexical scoring and Dense+BM25 score fusion for Hermes-Mem0."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

# Latin/alphanumeric/identifier tokens, including CLI flags (--dry-run, -v),
# error codes (ERR_4012), model names (bge-m3), paths (foo/bar), versions (v2.0.10).
_LATIN_TOKEN_RE = re.compile(r"(?:--?[a-z0-9][a-z0-9_.\-/]*|[a-z0-9][a-z0-9_.\-/]*)")
_SUBPART_SPLIT_RE = re.compile(r"[-_./]+")

# Contiguous CJK Unified Ideograph runs for character + bigram tokenization.
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")

_BM25_NORM_K = 1.5
_DENSE_BM25_WEIGHT = 0.20
_BM25_RESCUE_THRESHOLD = 0.40
_BM25_RESCUE_BASE = 0.40
_BM25_RESCUE_WEIGHT = 0.35


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize text for bilingual (Latin/identifier + CJK) BM25 matching.

    - Extracts lowercased Latin/alphanumeric/identifier tokens preserving internal
      ``-``, ``_``, ``.``, ``/`` and leading ``-``/``--`` CLI flag prefixes, plus
      their split sub-parts (e.g. ``hermes-mem0`` -> ``hermes-mem0``, ``hermes``, ``mem0``).
    - Extracts CJK characters and adjacent CJK bigrams for Chinese keyword recall.
    """
    if not isinstance(text, str) or not text:
        return []

    tokens: list[str] = []
    lowered = text.lower()

    for match in _LATIN_TOKEN_RE.finditer(lowered):
        tok = match.group(0).rstrip(".-/")
        if not tok:
            continue
        tokens.append(tok)
        parts = [p for p in _SUBPART_SPLIT_RE.split(tok) if p]
        if len(parts) > 1 or (len(parts) == 1 and parts[0] != tok):
            for part in parts:
                if part != tok:
                    tokens.append(part)

    for match in _CJK_RUN_RE.finditer(text):
        run = match.group(0)
        for ch in run:
            tokens.append(ch)
        for i in range(len(run) - 1):
            tokens.append(run[i : i + 2])

    return tokens


def bm25_score_corpus(
    query: str,
    docs: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
    delta: float = 1.0,
) -> list[float]:
    """Compute Okapi BM25+ scores for ``query`` over ``docs``.

    Returns a list of non-negative float scores aligned with ``docs``.
    """
    if not docs:
        return []

    q_tokens = tokenize_for_bm25(query)
    if not q_tokens:
        return [0.0] * len(docs)

    n_docs = len(docs)
    doc_tokens = [tokenize_for_bm25(d if isinstance(d, str) else "") for d in docs]
    doc_lens = [len(dt) for dt in doc_tokens]
    avgdl = sum(doc_lens) / n_docs if n_docs > 0 else 0.0
    if avgdl <= 0.0:
        return [0.0] * n_docs

    unique_q = list(dict.fromkeys(q_tokens))
    doc_freqs: dict[str, int] = {t: 0 for t in unique_q}
    doc_counters: list[Counter[str]] = []
    for dt in doc_tokens:
        cnt = Counter(dt)
        doc_counters.append(cnt)
        for t in unique_q:
            if cnt[t] > 0:
                doc_freqs[t] += 1

    idf: dict[str, float] = {
        t: math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
        for t, df in doc_freqs.items()
    }

    scores: list[float] = []
    for cnt, dl in zip(doc_counters, doc_lens):
        if dl == 0:
            scores.append(0.0)
            continue
        score = 0.0
        length_norm = k1 * (1.0 - b + b * (dl / avgdl))
        for t in q_tokens:
            tf = cnt[t]
            if tf > 0:
                score += idf[t] * ((tf * (k1 + 1.0)) / (tf + length_norm) + delta)
        scores.append(score)

    return scores


def _result_key(item: dict[str, Any]) -> str:
    raw_id = item.get("id")
    if raw_id is not None and str(raw_id):
        return f"id:{raw_id}"
    mem = item.get("memory", "")
    return f"mem:{mem if isinstance(mem, str) else ''}"


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        parsed = float(val)
    except (ValueError, TypeError):
        return default
    return parsed if math.isfinite(parsed) else default


def fuse_dense_and_bm25(
    query: str,
    dense_results: list[dict[str, Any]],
    corpus_results: list[dict[str, Any]],
    *,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Fuse dense vector results with BM25 lexical scores over ``corpus_results``.

    - Normalizes positive BM25 scores via ``score / (score + 1.5)``.
    - Boosts dense hits with positive BM25: ``min(1.0, dense + 0.20 * bm25_norm)``.
    - Rescues pure BM25 hits not in dense results when ``bm25_norm >= 0.40``
      with ``0.40 + 0.35 * bm25_norm``.
    - Deduplicates by ``id`` (falling back to ``memory`` text) without mutating
      caller dicts, and returns the top ``top_k`` sorted descending by ``score``.
    """
    valid_corpus = [r for r in (corpus_results or []) if isinstance(r, dict)]
    docs = [r.get("memory", "") if isinstance(r.get("memory"), str) else "" for r in valid_corpus]
    raw_bm25 = bm25_score_corpus(query, docs)

    bm25_by_key: dict[str, tuple[float, dict[str, Any]]] = {}
    for item, raw_score in zip(valid_corpus, raw_bm25):
        norm = (raw_score / (raw_score + _BM25_NORM_K)) if raw_score > 0.0 else 0.0
        key = _result_key(item)
        prev = bm25_by_key.get(key)
        if prev is None or norm > prev[0]:
            bm25_by_key[key] = (norm, item)

    merged: dict[str, dict[str, Any]] = {}
    for item in dense_results or []:
        if not isinstance(item, dict):
            continue
        key = _result_key(item)
        dense_score = _safe_float(item.get("score"), 0.0)
        bm25_entry = bm25_by_key.get(key)
        bm25_norm = bm25_entry[0] if bm25_entry is not None else 0.0
        if bm25_norm > 0.0:
            fused = min(1.0, dense_score + _DENSE_BM25_WEIGHT * bm25_norm)
        else:
            fused = dense_score
        fused_rounded = round(fused, 4)
        prev_merged = merged.get(key)
        if prev_merged is None or fused_rounded > prev_merged["score"]:
            merged[key] = {**item, "score": fused_rounded}

    for key, (bm25_norm, item) in bm25_by_key.items():
        if key in merged:
            continue
        if bm25_norm >= _BM25_RESCUE_THRESHOLD:
            fused = _BM25_RESCUE_BASE + _BM25_RESCUE_WEIGHT * bm25_norm
            merged[key] = {**item, "score": round(fused, 4)}

    ranked = sorted(merged.values(), key=lambda r: r["score"], reverse=True)
    return ranked[: max(0, top_k)]
