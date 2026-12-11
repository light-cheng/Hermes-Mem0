# Hermes-Mem0

[English](README.md) | [简体中文](README.zh-CN.md)

An enhanced [Mem0](https://mem0.ai) long-term memory provider plugin for **Hermes Agent** (`plugin.yaml` name: `hermes-mem0`), built on top of the upstream `hermes-plugin-mem0` v1.3.0 baseline.

> Packaged as an independent plugin (`hermes-mem0`) so `hermes update` never overwrites your enhancements, while remaining 100% backward-compatible with existing `$HERMES_HOME/mem0.json` configurations.

---

## Highlights

### Core Reliability & Signal-to-Noise (P0)
- **Smarter `sync_turn`**:
  - **Embedder-aware truncation**: Automatically defaults to `3000` chars for long-context embedders (`bge-m3`, `text-embedding-3-*`, `jina-embeddings-v3`, `qwen3-embedding`, etc.) and `450` chars for 512-token models, overridable via `sync_max_chars`.
  - **`agent_context` isolation**: Automatically skips background turn writes for `cron`, `subagent`, and `flush` contexts (`sync_allowed_contexts: ["primary"]`).
  - **Capture noise filtering**: Reuses Hermes `is_trivial_prompt` and filters bilingual short acknowledgements, ultra-short inputs, pure fenced-code/log pastes, and `<memory-context>` echoes.
  - **Same-turn explicit dedup**: Tracks explicit `mem0_add` writes in the current turn and skips duplicate automatic extraction at turn end.
- **Score-thresholded & Budget-aware `prefetch`**:
  - Filters weak matches below `prefetch_min_score` (default `0.35`).
  - Caps injected context to `prefetch_max_tokens` (default `1800`) using a zero-dependency CJK+Latin token estimator.
  - Adapts dynamically to `remaining_tokens` from `on_turn_start` (halves budget below `4000`, skips recall below `1500`).
- **Pre-compression Memory Checkpoint (`on_pre_compress`, v2)**:
  - Implements Hermes `PRE_COMPRESS_CHECKPOINT_API_VERSION = 2` (independent of `sync_enabled`).
  - Synchronous fail-closed when `require_checkpoint=True`; non-blocking background thread when `require_checkpoint=False`.

### Observability & Long-term Governance (P1)
- **Hermes Desktop / Dashboard Config UI (`config_schema.py`)**: Declares a pure-data `ProviderConfigSchema` (`STORAGE_PROVIDER`) so all connection, sync, pre-compress, prefetch, and hybrid-search settings can be configured directly from Hermes Dashboard/Desktop with validation, secret redaction, and `0600` atomic writes.
- **Deterministic Recall Indicator (`recall_status()`)**: Reports `RecallStatus(provider_label="Mem0", count=n)` for the current turn only (never stale across turns).
- **Circuit-Breaker Degradation Notices (`notice_callback`)**: Supports Hermes 1.0.0 `notice_callback` to emit a sticky `AgentNotice` warning once when the Mem0 circuit breaker opens (and resets on backend recovery), while safely no-oping on older Hermes versions.
- **Read-only Diagnostic Tools**:
  - `mem0_status`: Inspect mode, backend connectivity, Qdrant collection count, circuit breaker state, workspace, hybrid mode, and last recall/sync status—works even when the breaker is open and strictly redacts all secrets.
  - `mem0_list`: Paginated browsing (`limit`, `offset`) of stored memories for the active `user_id`.
- **Pre-write Similarity Check for `mem0_add`**:
  - Runs a lightweight `search(top_k=3)` before verbatim writes (`add_dedup_threshold: 0.92`); returns existing `similar_memories` to guide `mem0_update` instead of duplicating. Supports optional `infer` and `force` parameters.
- **Lightweight Offline Maintenance (`_maintain.py`)**:
  - 3-stage pipeline: Unicode NFC exact deduplication → cosine vector clustering + LLM `keep / merge / delete` recommendations → `--dry-run` Markdown preview by default, with mandatory `0600` rollback JSON snapshot before `--apply`.

### Advanced Retrieval (P2)
- **Light Workspace Weighting (`agent_workspace`)**: Tags writes with normalized `metadata.workspace` (git repo root name or directory basename) and lightly boosts matching workspace memories (`workspace_boost: 1.1`) *after* raw-score threshold filtering, preserving global personal memory continuity.
- **Zero-dependency Dense + BM25 Hybrid Search (`hybrid_search: true`)**: Fuses dense vector recall with Okapi BM25+ lexical scoring (supporting CLI flags, error codes, identifiers, and CJK unigrams/bigrams) in OSS mode—works immediately on existing Qdrant collections without re-indexing.

### Multi-Agent & Group Chat Support (v0.1.3)
- **Automatic `agent_id` Resolution & Gateway Cache Invalidation (`identity_signature()`)**: Resolves `agent_id` automatically with precedence `explicit non-default config > agent_identity > profile dir name > "hermes"`, attaches `metadata.agent_id` on every write, and exposes a cheap read-only `identity_signature()` so multiplexed gateways bust cached agents when `mode`, `user_id`, `agent_id`, or `agent_scope` changes.
- **Per-Agent Retrieval Scope (`agent_scope` & `agent_boost`)**: Supports `"boost"` (default: recall all user memories and boost current-agent hits via `agent_boost: 1.1`, smoothly combined with `workspace_boost` after raw-score threshold filtering), `"global"` (all agents equally), and `"strict"` (filter strictly to the current `agent_id`).
- **Group Chat Bot-Turn Filtering (`sync_skip_bot_turns`)**: Honors Hermes `turn_author` (`sync_turn`) and `author_is_bot` (`on_turn_start`) to skip extracting memories from other bots' messages in multi-bot group chats by default (`sync_skip_bot_turns: true`).
- **Automatic Profile Bootstrap (`on_profile_created`)**: When a new Hermes profile is created, automatically copies the default profile's Mem0 config into the new profile's `hermes-mem0.json` (`0600`) with `agent_id` set to the profile name—never overwriting an existing config.

---

## Installation

### 1. Copy plugin into Hermes plugins directory

```bash
git clone https://github.com/light-cheng/Hermes-Mem0.git ~/.hermes/plugins/hermes-mem0
hermes plugins enable hermes-mem0
```

## Configuration

You can configure `hermes-mem0` either from the **Hermes Desktop / Dashboard UI** (via `config_schema.py`, which validates inputs, stores `MEM0_API_KEY` in `.env`, redacts nested OSS secrets, and writes `$HERMES_HOME/hermes-mem0.json` with `0600` permissions) or by editing `$HERMES_HOME/hermes-mem0.json` directly.

Configuration layers as: **environment variables < `$HERMES_HOME/mem0.json` < `$HERMES_HOME/hermes-mem0.json`**.

Example `$HERMES_HOME/hermes-mem0.json` (OSS mode with Qdrant):

```json
{
  "mode": "oss",
  "agent_id": "hermes",
  "user_id": "your-user-id",
  "sync_enabled": false,
  "sync_max_chars": 3000,
  "sync_allowed_contexts": ["primary"],
  "sync_filter_enabled": true,
  "sync_skip_bot_turns": true,
  "sync_dedup_threshold": 0.85,
  "prefetch_top_k": 10,
  "prefetch_min_score": 0.35,
  "prefetch_max_tokens": 1800,
  "prefetch_low_context_tokens": 4000,
  "prefetch_skip_tokens": 1500,
  "pre_compress_enabled": true,
  "pre_compress_max_messages": 40,
  "pre_compress_max_chars": 12000,
  "add_dedup_threshold": 0.92,
  "workspace_boost": 1.1,
  "agent_scope": "boost",
  "agent_boost": 1.1,
  "hybrid_search": true,
  "oss": {
    "llm": {
      "provider": "openai",
      "config": {
        "model": "gpt-5-mini",
        "openai_base_url": "https://api.openai.com/v1",
        "api_key": "YOUR_LLM_API_KEY"
      }
    },
    "embedder": {
      "provider": "openai",
      "config": {
        "model": "bge-m3",
        "openai_base_url": "http://127.0.0.1:8000/v1",
        "api_key": "YOUR_EMBEDDER_API_KEY"
      }
    },
    "vector_store": {
      "provider": "qdrant",
      "config": {
        "collection_name": "mem0",
        "embedding_model_dims": 1024,
        "url": "http://127.0.0.1:6333"
      }
    }
  }
}
```

### 3. Activate `hermes-mem0`

Use the Hermes CLI (recommended):

```bash
hermes config set memory.provider hermes-mem0
```

Or set it manually in `~/.hermes/config.yaml`:

```yaml
memory:
  provider: hermes-mem0
```

### 4. Verify

```bash
hermes plugins validate ~/.hermes/plugins/hermes-mem0
hermes plugins doctor hermes-mem0
hermes memory status
```

---

## Tools Provided

| Tool | Description |
| :--- | :--- |
| `mem0_search` | Semantic / hybrid search with optional `top_k` and `rerank` |
| `mem0_add` | Store a durable fact verbatim (with pre-write dedup check, optional `infer` & `force`) |
| `mem0_update` | Update an existing memory by ID (ownership-checked) |
| `mem0_delete` | Delete an obsolete memory by ID (ownership-checked) |
| `mem0_list` | Paginated read-only listing (`limit`, `offset`) |
| `mem0_status` | Read-only health, collection count, breaker state, and recall/sync diagnostics |

---

## Offline Maintenance CLI

```bash
# Safe dry-run preview (default — zero writes)
PYTHONPATH=~/.hermes/hermes-agent \
  ~/.hermes/hermes-agent/venv/bin/python ~/.hermes/plugins/hermes-mem0/_maintain.py --dry-run

# Apply changes (writes a 0600 rollback snapshot under $HERMES_HOME/backups/ first)
PYTHONPATH=~/.hermes/hermes-agent \
  ~/.hermes/hermes-agent/venv/bin/python ~/.hermes/plugins/hermes-mem0/_maintain.py --apply
```

---

## Privacy & Disclosure

- **Origin & Lineage**: **Derived from `mem0`** — evolved from upstream [`mem0ai/mem0`](https://github.com/mem0ai/mem0) (`integrations/hermes-plugin-mem0` v1.3.0) and packaged as an independent plugin (`hermes-mem0`) with substantial architectural and capability extensions:
  - Layered configuration (`env < mem0.json < hermes-mem0.json`) and declarative Hermes Desktop/Dashboard `config_schema.py` (`0600` atomic writes, secret redaction).
  - Embedder-aware `sync_turn` truncation, `agent_context` and group-chat bot-turn isolation, bilingual noise filtering, and same-turn explicit dedup.
  - Score-thresholded and token-budgeted `prefetch`, Hermes v2 `on_pre_compress` checkpointing, and zero-dependency Dense + BM25+ hybrid search in OSS mode.
  - Multi-agent identity & scoping (`agent_id` resolution, `identity_signature()`, `agent_scope` / `agent_boost`, `workspace_boost`, `on_profile_created`), read-only diagnostics (`mem0_status`, `mem0_list`), pre-write similarity checks (`mem0_add`), and offline maintenance (`_maintain.py`).
- **Network & Data Flow**: Conversation turns (via `sync_turn` or `on_pre_compress`), explicit memory operations, and recall queries are transmitted to the Mem0 backend configured by the user:
  - **Platform mode**: sends data to Mem0 Cloud (`api.mem0.ai`).
  - **Self-Hosted / OSS mode**: sends data only to the user-configured LLM, Embedder, and Vector Store endpoints.
  - Credentials are managed through Hermes `secret_scope` / `$HERMES_HOME/.env` (with `0600` permissions on `$HERMES_HOME/hermes-mem0.json` for OSS config), are redacted in status/config views, and are never written to logs.
- **Upstream Telemetry**: The underlying `mem0ai` Python library enables anonymous PostHog usage telemetry by default. Set `MEM0_TELEMETRY=false` in your environment (or `$HERMES_HOME/.env`) to disable it.
- **Local Setup & Containers**: Running interactive setup (`hermes memory setup`) in local mode may start local Docker (`pgvector`) and Ollama containers/services if selected.

---

## Development & Testing

```bash
PYTHONPATH=~/.hermes/hermes-agent:.. \
  ~/.hermes/hermes-agent/venv/bin/python -m pytest -v
```

- **Technical Specification**: [docs/spec.md](docs/spec.md)
- **Optimization Review**: [docs/optimization-review.md](docs/optimization-review.md)
- **Related Reference**: [DSH-Mem0](https://github.com/light-cheng/DSH-Mem0)

## License

Dual-licensed under Apache-2.0 AND MIT (see [LICENSE](LICENSE)).
