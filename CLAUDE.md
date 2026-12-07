# Hermes-Mem0: project rules

## Safety & testing boundaries

- **Never touch production memories**: tests and manual debugging must use an isolated test `user_id` and a dedicated test Qdrant collection (never the live `mem0` collection or real user id).
- **Never modify `~/.hermes/plugins/mem0` in place** during exploratory work without recording what changed and keeping a clean rollback path.
- **No secrets in repo**: never commit API keys from `~/.hermes/mem0.json` or `~/.hermes/.env`.
- **Keep dependency bounds Hermes-compatible**: `pyproject.toml` dependency upper bounds must remain compatible with Hermes's pinned environment (see `~/.hermes/plugins/mem0/pyproject.toml`).
