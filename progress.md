# Hermes-Mem0 Progress

> Living milestone tracker for **Hermes-Mem0** (`plugin.yaml` name: `hermes-mem0`). Updated continuously across releases.

## Releases & Milestones

| Version | Status | Scope | Verification | Links |
| :--- | :--- | :--- | :--- | :--- |
| **v0.1.0** | Done | Initial standalone plugin (`hermes-mem0`); P0 (`sync_turn`, `prefetch` threshold + token budget, `on_pre_compress` v2); P1 (`recall_status`, `mem0_status`, `mem0_list`, `mem0_add` dedup, `_maintain.py`); P2 (`agent_workspace` boost, zero-dep Dense+BM25 hybrid search); bilingual README & sanitized docs | 82/82 unit tests, isolated live Qdrant/bge-m3/LLM E2E, `validate` & `doctor` | [PR #1](https://github.com/light-cheng/Hermes-Mem0/pull/1) · [Release v0.1.0](https://github.com/light-cheng/Hermes-Mem0/releases/tag/v0.1.0) |
| **v0.1.1** | Done | Hermes Agent v1.0.0 compatibility: `notice_callback` sticky degradation warning on circuit-breaker trip; standalone `_maintain.py` loader (no `PYTHONPATH=~/.hermes/plugins` shadowing `mem0ai`); README CLI fixes | 86/86 unit tests, Hermes v1.0.0 `validate` & `doctor` & standalone `_maintain.py --dry-run` | [PR #2](https://github.com/light-cheng/Hermes-Mem0/pull/2) · [Release v0.1.1](https://github.com/light-cheng/Hermes-Mem0/releases/tag/v0.1.1) |
| **v0.1.2** | In Progress | Hermes Desktop/Dashboard declarative config UI: `config_schema.py` (`ProviderConfigSchema`, `STORAGE_PROVIDER`) + `read_config_fields()` / `write_config_fields()` with validation & secret safety | Planned: schema loader + round-trip + validation unit tests & Hermes v1.0.0 `validate` | — |

## Current Active Work (`v0.1.2`)
- [ ] Declare `CONFIG_SCHEMA` in `config_schema.py` (pure-data module, grouped inline + modal fields for connection, sync, prefetch, pre-compress, dedup, workspace, and hybrid search).
- [ ] Implement `read_config_fields()` and `write_config_fields()` on `Mem0MemoryProvider` (layered `mem0.json` < `hermes-mem0.json`, `0o600` atomic writes, preserving nested `oss` config, strict `ValueError` validation, never leaking stored secrets).
- [ ] Add `tests/test_config_schema.py` covering Hermes schema discovery, field coercion, `None` clearing, validation errors, and secret handling.
- [ ] Update bilingual READMEs, bump version to `0.1.2`, merge PR #3, publish bilingual Release `v0.1.2`, and sync to Hermes v1.0.0.

## Backlog (Future)
- Optional `backup_paths()` implementation for local-file Qdrant mode.
- Optional `identity_signature()` / `turn_author` support for multi-user shared gateway sessions.
- Upstream PR evaluation for selected P0/P1 improvements to official `hermes-plugin-mem0`.
