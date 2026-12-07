# Hermes Mem0 接入优化 Review

- **评审对象**：Hermes `mem0` 记忆插件及其本机部署配置
- **评审日期**：2026-12-08
- **核心代码与配置**：
  - 插件主入口：`~/.hermes/plugins/mem0/__init__.py`
  - 后端适配：`~/.hermes/plugins/mem0/_backend.py`
  - 宿主记忆框架：`~/.hermes/hermes-agent/agent/memory_provider.py`、`~/.hermes/hermes-agent/agent/memory_manager.py`、`~/.hermes/hermes-agent/agent/turn_context.py`
  - 本机配置：`~/.hermes/mem0.json`、`~/.hermes/config.yaml`

---

## 一、现状盘点

### 1. 本机运行态
- **模式**：`oss`，调用官方 Python `mem0` SDK `2.0.10` + 独立 Qdrant Server（`http://127.0.0.1:6333`）
- **当前存量**：Qdrant `mem0` 集合（1024 维 Cosine，已开启 `bm25` sparse vector）
- **模型配置**：
  - Embedder：`bge-m3`（本地 OpenAI 兼容接口，8192 tokens 上下文）
  - LLM：本地 OpenAI 兼容网关轻量模型
- **写入状态**：`sync_enabled: false`（已手动关闭自动回合同步），当前主要依赖：
  - Hermes 内置 `MEMORY.md` / `USER.md` 承担核心画像与稳定事实；
  - Agent 显式调用 `mem0_add` 写入长尾事实；
  - 每轮 `prefetch()` 自动语义召回。

### 2. 现有优势（应保留）
1. **标准组件与低升级成本**：直接封装官方 `mem0` SDK 和独立 Qdrant Server，天然兼容上游迭代、多进程并发与 HNSW/BM25 索引，插件本体仅约 850 行。
2. **宿主安全与容错边界清晰**：`MemoryManager` 统一承担 egress 敏感信息脱敏、`_StuckCallGate` 防线程卡死、`StreamingContextScrubber` 防止 `<memory-context>` 泄露给用户。
3. **前缀缓存友好**：静态信息放 `MEMORY.md`/`USER.md`，动态 `prefetch` 通过 `api_content` sidecar 挂在当前 user 消息上，不破坏系统提示词缓存。
4. **跨端统一身份**：基于 `user_id` + `metadata.channel` 支持 CLI / Telegram 等多网关共享同一份个人记忆。

---

## 二、问题清单与优化建议（按优先级）

### P0（高收益、直接解决当前痛点）

#### 1. 重构 `sync_turn`：解决截断过严、无过滤、污染风险
- **现状问题**：
  - `__init__.py` 中 `_SYNC_MSG_MAX_CHARS = 450` 默认值过小（为 512-token 小模型妥协），但你实际使用的是 `bge-m3`（8192 tokens），默认设置会直接把长对话拦腰截断。
  - `sync_turn()` 不区分对话价值，寒暄、简短确认、纯命令输出、工具调用中间噪声都会被送去抽取；也没有检查 `agent_context`（`subagent` / `cron` / `flush`），定时任务和子代理同样可能触发记忆写入。
  - 同一轮内若 Agent 已显式调用 `mem0_add`，自动 `sync_turn` 会再抽一遍，产生重复条目。
- **优化方案**：
  1. 在 `mem0.json` 中显式配置合理的 `sync_max_chars`（如 `2000`–`4000`），或在插件中根据 `embedder` 模型能力给出更合理的默认值。
  2. 在 `initialize()` 中记录 `agent_context`，对 `cron` / `subagent` / `flush` 默认跳过自动写入（可通过配置开关覆盖）。
  3. 吸收 DSH-Mem0 的捕获过滤思路：复用 `is_trivial_prompt` 并扩展对纯确认/纯命令/工具中间叙述的过滤，只同步真实用户消息与最终回复。
  4. 记录本轮显式 `mem0_add` 的文本或 ID，自动同步前跳过高度重复的事实。
- **验收标准**：重新开启 `sync_enabled: true` 后，长对话不再被 450 字截断；cron/subagent 不向主库写入噪音；单轮显式 `mem0_add` + 自动同步不产生重复记忆。

#### 2. 为 `prefetch` 增加分数阈值过滤与 Token 预算控制
- **现状问题**：
  - `__init__.py` 中 `_start_prefetch()` 直接取 `top_k=10`（未传分数阈值），所有返回的记忆无条件拼接为 `## Mem0 Memory` 注入上下文。
  - 不感知 `on_turn_start` 传入的 `remaining_tokens`，在上下文接近上限时仍全量注入。
- **优化方案**：
  1. 在 `mem0.json` 中支持 `prefetch_min_score`（例如默认 `0.35`，可按 `bge-m3` 实测分布微调）与 `prefetch_max_tokens`（例如默认 `1500`–`2200`）。
  2. 过滤掉 `score < prefetch_min_score` 的弱相关结果，按相关性降序截断至预算上限。
  3. 读取 `on_turn_start(..., remaining_tokens=...)`，当剩余上下文紧张时自动减半预算或跳过召回（对齐 DSH-Mem0 与 Strata 的预算协商思路）。
- **验收标准**：不相关的问题不再注入低分记忆；长记忆不会挤爆上下文窗口。

#### 3. 接入 `on_pre_compress()` 钩子做压缩前记忆 Checkpoint
- **现状问题**：
  - Hermes 宿主 `MemoryProvider` 提供了 `on_pre_compress()`（支持 v2 checkpoint 协议），但 `plugins/mem0` 未实现。
  - 当你保持 `sync_enabled: false` 时，长会话发生上下文压缩会直接丢弃未显式 `mem0_add` 的重要细节。
- **优化方案**：
  - 实现 `on_pre_compress()`：在会话即将压缩时，将待压缩区间内的关键用户/助手对话批量送入 Mem0 抽取一次（带过滤与脱敏）。
  - 这样即使保持每轮 `sync_enabled: false`，也能在长对话压缩节点低成本沉淀长期记忆，信噪比远高于每轮全量同步。
- **验收标准**：长会话触发压缩时，重要决策和偏好自动进入 Mem0，且不阻塞正常对话。

---

### P1（可观测性与长期治理）

#### 4. 实现 `recall_status()` 与补齐诊断工具
- **现状问题**：
  - `plugins/mem0` 未实现 `recall_status()`，用户在 CLI / Telegram / Desktop 界面看不到本轮是否命中了 Mem0 记忆。
  - 工具集只有 `mem0_search` / `mem0_add` / `mem0_update` / `mem0_delete`，缺少只读状态检查和浏览能力。
- **优化方案**：
  1. 在 `prefetch()` 完成后记录最近一次命中的条数，实现 `recall_status()` 返回 `RecallStatus(provider_label="Mem0", count=n)`。
  2. 新增 `mem0_status`（返回当前 mode、后端连通性、集合条数、熔断状态、最后召回/写入状态，不泄露 key）和 `mem0_list`（分页查看最近写入的记忆）。
- **验收标准**：命中记忆时界面显示确定性提示；Agent 和用户可随时自检 Mem0 健康状态与存量。

#### 5. 引入轻量级记忆治理（防长期膨胀与矛盾堆积）
- **现状问题**：
  - 当前 Qdrant 集合只有写入和零星手动删除，没有任何去重、过期清理或冲突合并机制；长期运行后旧事实会与新事实并存。
- **优化方案**：
  - 不必在插件内重造一整套 GUI 维护引擎，可在 Hermes 中提供一个可手动或定时（cron）触发的维护命令（如 `hermes memory maintain`）：
    1. 精确规范化文本去重（Unicode NFC + 大小写/空白折叠）；
    2. 按向量聚类将高相似/潜在矛盾记忆分组，调用配置好的轻量 LLM 输出 `merge / delete / keep` 建议；
    3. 默认输出预览报告，确认后再执行删除/合并。
- **验收标准**：能安全清理重复和已过时记忆，且执行前有可审阅的预览清单。

#### 6. 评估 `mem0_add` 的去重/更新策略
- **现状问题**：
  - `__init__.py` 第 365 行对 `mem0_add` 硬编码 `infer=False`，原样写入，容易与已有事实产生语义重复或直接冲突。
- **优化方案**：
  - 写入前用待写入内容先做一次轻量 `search(top_k=3)`：若存在高度近似条目（例如余弦 > 0.92），在工具返回值中提示已存在的相似 `memory_id`，引导模型改用 `mem0_update` 而不是重复 `mem0_add`；或允许通过参数可选 `infer=True`。

---

### P2（进阶增强）

#### 7. 利用 `agent_workspace` 做轻度作用域加权
- **现状问题**：`initialize()` 传入的 `agent_workspace` 被忽略，个人生活记忆与特定工程目录记忆混在同一空间。
- **优化方案**：写入时将规范化的 `workspace`（或 git 仓库名）记入 `metadata.workspace`；召回时仍保持跨端全局可见，但对匹配当前 `workspace` 的结果给予轻微加权（如 `×1.1`），避免打破个人助理的全局连贯性，同时提升工程场景相关性。

#### 8. 充分利用 Qdrant 已开启的 BM25 能力
- **现状问题**：本机 Qdrant `mem0` 集合 schema 中已存在 `sparse_vectors.bm25`，但插件调用仅走默认语义检索。
- **优化方案**：确认当前 `mem0` SDK `2.0.10`（或升级到最新 `2.2.x`）在 OSS Qdrant 模式下是否正确触发 hybrid search / rerank，并在配置中显式开启与验证对精确关键词（命令名、人名、项目代号）的召回效果。

---

## 三、推荐实施顺序

1. **立刻可做的配置调整**：在 `mem0.json` 中显式设置 `sync_max_chars: 3000`（若未来打算开同步），检查 `mem0ai` SDK 是否值得从 `2.0.10` 升到 `2.2.x`。
2. **第一阶段（补齐核心短板）**：实现 `prefetch` 分数阈值 + token 预算、`recall_status()`、`on_pre_compress()`、以及 `agent_context` 写入隔离。
3. **第二阶段（长期治理）**：补齐 `mem0_status` / `mem0_list` 与轻量离线巡检命令。
