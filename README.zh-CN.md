# Hermes-Mem0

[English](README.md) | [简体中文](README.zh-CN.md)

面向 **Hermes Agent** 的增强型 [Mem0](https://mem0.ai) 长期记忆插件（`plugin.yaml` 名称：`hermes-mem0`），基于上游 `hermes-plugin-mem0` v1.3.0 构建。

> 作为独立插件（`hermes-mem0`）打包，避免被 `hermes update` 覆盖；配置加载按 `环境变量 < mem0.json < hermes-mem0.json` 分层，100% 向后兼容现有 `mem0.json`。

---

## 核心特性

### P0：核心可靠性与信噪比
- **重构 `sync_turn`**：
  - **Embedder 感知截断**：对长上下文向量模型（`bge-m3`、`text-embedding-3-*`、`jina-embeddings-v3`、`qwen3-embedding` 等）默认放宽至 `3000` 字符，512-token 小模型回退 `450` 字符，支持通过 `sync_max_chars` 显式覆盖。
  - **`agent_context` 写入隔离**：默认仅允许 `primary` 上下文自动写入（`sync_allowed_contexts: ["primary"]`），自动跳过 `cron`、`subagent`、`flush`。
  - **低价值噪声过滤**：复用 Hermes `is_trivial_prompt`，扩展中英文短确认/寒暄、极短文本、纯代码块/日志粘贴过滤，并剥离 `<memory-context>` 防止回声污染。
  - **同轮显式写入去重**：记录本轮已通过 `mem0_add` 显式写入的事实，回合结束自动同步前跳过高度重复内容。
- **`prefetch` 分数阈值与 Token 预算控制**：
  - 过滤低于 `prefetch_min_score`（默认 `0.35`）的弱相关记忆。
  - 使用零依赖中英文混合 Token 估算器，将注入内容严格控制在 `prefetch_max_tokens`（默认 `1800`）内。
  - 动态感知 `on_turn_start` 传入的 `remaining_tokens`（低于 `4000` 减半预算，低于 `1500` 跳过本轮召回）。
- **压缩前记忆 Checkpoint（`on_pre_compress`，v2 协议）**：
  - 实现 Hermes `PRE_COMPRESS_CHECKPOINT_API_VERSION = 2`（独立于 `sync_enabled`，即使关闭每轮同步，长会话压缩时仍可自动沉淀重要决策与偏好）。
  - `require_checkpoint=True` 时同步 fail-closed；常规压缩（`False`）走后台线程非阻塞执行。

### P1：可观测性与长期治理
- **Hermes Desktop / Dashboard 声明式配置面板（`config_schema.py`）**：提供纯数据 `ProviderConfigSchema`（`STORAGE_PROVIDER`），可直接在 Hermes Desktop / Dashboard 图形界面中配置连接、同步、压缩前 Checkpoint、召回阈值与混合检索参数，内置参数校验、密钥脱敏与 `0600` 原子写入。
- **确定性命中指示（`recall_status()`）**：每轮准确上报 `RecallStatus(provider_label="Mem0", count=n)`，未命中立即清零，绝不残留上一轮计数。
- **断路器降级通知（`notice_callback`）**：支持 Hermes 1.0.0 `notice_callback`，断路器触发时发送一次持久 `AgentNotice` 告警（后端恢复后重置），旧版 Hermes 自动静默降级。
- **只读诊断工具**：
  - `mem0_status`：查看运行模式、后端连通性、Qdrant 集合条数、断路器状态、当前工作区、混合检索状态与最近召回/同步记录；断路器打开或后端不可用时仍可返回可读诊断，且严格脱敏不泄露密钥。
  - `mem0_list`：按 `limit` / `offset` 分页浏览当前 `user_id` 下的存量记忆。
- **`mem0_add` 写入前相似检测**：
  - 默认原样写入前执行轻量 `search(top_k=3)`（阈值 `add_dedup_threshold: 0.92`），命中高度近似条目时跳过写入并返回已有 `similar_memories` 引导模型使用 `mem0_update`；同时支持可选 `infer` 与 `force` 参数。
- **轻量离线记忆治理（`_maintain.py`）**：
  - 三阶段流水线：Unicode NFC 规范化精确去重 → 余弦向量聚类 + 轻量 LLM 输出 `keep / merge / delete` 建议 → 默认 `--dry-run` 输出 Markdown 审阅报告，`--apply` 执行前强制生成 `0600` 权限可回滚 JSON 快照。

### P2：进阶召回质量
- **轻度工作区作用域加权（`agent_workspace`）**：写入时自动附加规范化的 `metadata.workspace`（Git 仓库根名或目录名）；召回保持全局个人记忆可见，仅在原始分数通过阈值后对匹配当前工作区的条目施加轻度加权（`workspace_boost: 1.1`）。
- **零依赖 Dense + BM25 混合检索（`hybrid_search: true`）**：在 OSS 模式下将向量检索与 Okapi BM25+ 词法评分融合（支持命令行参数、错误码、项目代号及中文单字/双字切分），无需重建 Qdrant 索引即可立即提升精确关键词召回。

### 多 Agent 与群聊支持（v0.1.3）
- **自动 `agent_id` 解析与网关缓存签名（`identity_signature()`）**：按 `显式非默认配置 > agent_identity > Profile 目录名 > "hermes"` 优先级自动解析 `agent_id`，写入时同步附加 `metadata.agent_id`；并提供轻量只读的 `identity_signature()`，在 `mode`、`user_id`、`agent_id` 或 `agent_scope` 变更时自动失效多路复用网关中的缓存实例。
- **按 Agent 粒度的召回作用域（`agent_scope` 与 `agent_boost`）**：支持 `"boost"`（默认：召回该用户全部记忆，并在原始分数通过阈值后对当前 Agent 的记忆叠加 `agent_boost: 1.1`，与 `workspace_boost` 平滑组合）、`"global"`（所有 Agent 平等召回）与 `"strict"`（严格只召回当前 `agent_id` 的记忆）。
- **群聊 Bot 消息自动跳过（`sync_skip_bot_turns`）**：结合 Hermes `sync_turn(..., turn_author=...)` 与 `on_turn_start(..., author_is_bot=...)`，默认在多 Bot 群聊中跳过其他机器人发言的记忆提取（`sync_skip_bot_turns: true`）。
- **新建 Profile 自动引导配置（`on_profile_created`）**：创建新 Hermes Profile 时自动继承默认 Profile 的 Mem0 配置写入新 Profile 的 `hermes-mem0.json`（`0600` 权限），自动将 `agent_id` 设为 Profile 名称，且绝不覆盖已有配置。

---

## 安装与配置

### 1. 安装并启用插件

```bash
git clone https://github.com/light-cheng/Hermes-Mem0.git ~/.hermes/plugins/hermes-mem0
hermes plugins enable hermes-mem0
```

### 2. 配置插件（Dashboard 图形界面或 JSON 文件）

可通过 **Hermes Desktop / Dashboard 图形界面**直接配置（基于 `config_schema.py`，自动校验参数、将 `MEM0_API_KEY` 写入 `.env`、脱敏展示嵌套 OSS 密钥并以 `0600` 权限原子写入 `$HERMES_HOME/hermes-mem0.json`），也可手动编辑 `$HERMES_HOME/hermes-mem0.json`。

配置优先级：**环境变量 < `$HERMES_HOME/mem0.json` < `$HERMES_HOME/hermes-mem0.json`**。

OSS 模式示例（Qdrant）：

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

### 3. 激活 `hermes-mem0`

推荐使用 Hermes CLI：

```bash
hermes config set memory.provider hermes-mem0
```

或手动在 `~/.hermes/config.yaml` 中配置：

```yaml
memory:
  provider: hermes-mem0
```

### 4. 验证安装

```bash
hermes plugins validate ~/.hermes/plugins/hermes-mem0
hermes plugins doctor hermes-mem0
hermes memory status
```

---

## 提供的工具

| 工具名 | 说明 |
| :--- | :--- |
| `mem0_search` | 语义 / 混合检索，支持 `top_k` 与 `rerank` |
| `mem0_add` | 原样写入长期事实（内置写入前查重，支持可选 `infer` / `force`） |
| `mem0_update` | 按 ID 原地更新记忆（校验归属） |
| `mem0_delete` | 按 ID 删除过时记忆（校验归属） |
| `mem0_list` | 只读分页浏览记忆（`limit` / `offset`） |
| `mem0_status` | 只读健康检查、集合条数、断路器状态与召回/同步诊断 |

---

## 离线巡检与治理命令

```bash
# 默认 dry-run 预览（零写入）
PYTHONPATH=~/.hermes/hermes-agent \
  ~/.hermes/hermes-agent/venv/bin/python ~/.hermes/plugins/hermes-mem0/_maintain.py --dry-run

# 确认后执行（变更前自动在 $HERMES_HOME/backups/ 生成 0600 回滚快照）
PYTHONPATH=~/.hermes/hermes-agent \
  ~/.hermes/hermes-agent/venv/bin/python ~/.hermes/plugins/hermes-mem0/_maintain.py --apply
```

---

## 隐私与风险披露

- **来源与演化谱系**：**Derived from `mem0`** —— 基于上游 [`mem0ai/mem0`](https://github.com/mem0ai/mem0) 的 `integrations/hermes-plugin-mem0` v1.3.0 演化，并以独立插件（`hermes-mem0`）形式维护，核心架构与能力差异包括：
  - 分层配置（`环境变量 < mem0.json < hermes-mem0.json`）及 Hermes Desktop / Dashboard 声明式配置面板（`config_schema.py`，支持密钥脱敏与 `0600` 原子写入）。
  - Embedder 感知截断、`agent_context` 与群聊 Bot 消息隔离、中英文噪声过滤以及同轮显式写入去重。
  - 分数阈值与 Token 预算感知的 `prefetch`、Hermes v2 `on_pre_compress` 压缩前 Checkpoint、OSS 模式零依赖 Dense + BM25+ 混合检索。
  - 多 Agent 身份与作用域治理（自动 `agent_id` 解析、`identity_signature()`、`agent_scope` / `agent_boost`、`workspace_boost`、`on_profile_created`）、只读诊断工具（`mem0_status`、`mem0_list`）、写入前相似查重（`mem0_add`）以及离线记忆治理脚本（`_maintain.py`）。
- **网络与数据流向**：对话轮次（触发 `sync_turn` 或 `on_pre_compress` 时）、显式记忆读写操作与召回查询会发送至用户配置的 Mem0 后端：
  - **Platform 模式**：发送至 Mem0 云端接口（`api.mem0.ai`）。
  - **Self-Hosted / OSS 模式**：仅发送至用户自行配置的 LLM、Embedder 与 Vector Store 端点。
  - 凭据统一通过 Hermes `secret_scope` / `$HERMES_HOME/.env` 管理（OSS 配置文件 `$HERMES_HOME/hermes-mem0.json` 以 `0600` 权限保存），在状态诊断与配置视图中严格脱敏，绝不写入日志。
- **上游遥测说明**：底层 `mem0ai` Python 库默认开启匿名 PostHog 使用遥测；用户可在环境变量或 `$HERMES_HOME/.env` 中设置 `MEM0_TELEMETRY=false` 将其关闭。
- **本地安装与容器启动**：执行交互式初始化（`hermes memory setup`）并选择本地模式时，可能会在宿主机启动本地 Docker（`pgvector`）与 Ollama 容器/服务。

---

## 开发与测试

```bash
PYTHONPATH=~/.hermes/hermes-agent:.. \
  ~/.hermes/hermes-agent/venv/bin/python -m pytest -v
```

- **技术规格**：[docs/spec.md](docs/spec.md)
- **优化评审**：[docs/optimization-review.md](docs/optimization-review.md)
- **对照参考**：[DSH-Mem0](https://github.com/light-cheng/DSH-Mem0)

## 开源协议

Apache-2.0 AND MIT 双重许可（详见 [LICENSE](LICENSE)）。
