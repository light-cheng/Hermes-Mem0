# Hermes-Mem0 优化技术规格说明书（Spec）

- **状态**：Implemented & Verified（D1=A `hermes-mem0`、D2=A `mem0ai>=2.0.10,<3` + 零依赖 BM25 融合、D3=B v2 Checkpoint）
- **日期**：2026-12-08
- **依据文档**：[docs/optimization-review.md](optimization-review.md)
- **上游基线**：`hermes-plugin-mem0` v1.3.0（`~/.hermes/plugins/mem0`）
- **宿主契约**：Hermes Agent `MemoryProvider` / `MemoryManager`（`~/.hermes/hermes-agent/agent/memory_provider.py`、`memory_manager.py`）

---

## 1. 概述与目标

### 1.1 背景
当前 Hermes 可通过 `mem0` 插件接入 OSS 模式（`mem0ai 2.0.10` + 独立 Qdrant Server + `bge-m3` + OpenAI 兼容 LLM 网关）。现有实现具备组件标准、宿主容错清晰、前缀缓存友好、跨端统一身份等优势，但在自动同步质量、召回信噪比、上下文压缩沉淀、可观测性及长期记忆治理方面存在明显短板（详见 [docs/optimization-review.md](optimization-review.md)）。

### 1.2 目标（Goals）
1. **P0（核心可用性与信噪比）**：
   - 重构 `sync_turn()`：解除 450 字过严截断、按 `agent_context` 隔离写入、过滤低价值噪声对话、消除同轮显式 `mem0_add` 导致的重复抽取。
   - 增强 `prefetch()`：引入相关性分数阈值、Token 预算控制，并感知宿主传入的 `remaining_tokens`。
   - 接入 `on_pre_compress()`：在长会话压缩节点自动沉淀长期记忆，兼容 `sync_enabled: false` 的低噪音工作流。
2. **P1（可观测性与长期治理）**：
   - 实现 `recall_status()`，在 CLI / Telegram / Desktop 界面提供确定性命中提示。
   - 补齐 `mem0_status` 与 `mem0_list` 只读诊断工具。
   - 提供轻量离线/定时记忆维护命令（去重、聚类冲突检测、预览确认后执行）。
   - 为 `mem0_add` 增加写入前相似检测与可选 `infer` 模式。
3. **P2（进阶召回质量）**：
   - 利用 `agent_workspace` 对当前工程目录记忆做轻度加权，保持全局个人记忆连贯性。
   - 验证并启用 Qdrant 已开启的 `bm25` 混合检索能力。

### 1.3 非目标（Non-Goals）
- 不重写或替代官方 `mem0` Python SDK 与独立 Qdrant Server。
- 不在插件内构建常驻后台 Web/GUI 记忆管理后台。
- 不破坏 Hermes 前缀缓存策略（动态召回仍只走 `prefetch()`，静态说明走 `system_prompt_block()`）。
- 不破坏现有 `platform` / `self-hosted` / `oss` 三种模式的向后兼容性。

### 1.4 硬性约束与安全边界
1. **生产数据隔离**：所有自动化测试与手工调试必须使用独立测试 `user_id` 和独立 Qdrant collection（如 `mem0_test`），严禁触碰生产 `mem0` 集合或真实用户 ID。
2. **无密钥入库**：禁止将 `~/.hermes/mem0.json` 或 `~/.hermes/.env` 中的任何 API Key、真实 `user_id` 写入仓库或日志。
3. **多 Profile 隔离契约**：严格遵守 `MemoryProvider` 多路复用规范——每次 `register(ctx)` 返回新实例，所有配置/状态/连接绑定到实例，禁止引入 profile 相关的模块级或类级可变状态；所有后台线程必须通过 `spawn_context_thread` 启动。
4. **依赖兼容**：`pyproject.toml` 依赖版本上界必须与 Hermes 宿主锁定的虚拟环境兼容。

---

## 2. 前置架构决策（待确认）

在进入实现前，需要确认以下三项决策：

| 编号 | 决策项 | 选项 | 推荐方案与理由 |
| :--- | :--- | :--- | :--- |
| **D1** | **插件打包与 ID 策略** | A. 独立增强插件（`plugin.yaml` 中 `name: hermes-mem0`）<br>B. Fork 官方 `mem0` 插件原地替换 / 提上游 PR | **推荐 A（独立插件 `hermes-mem0`）**：避免被 `hermes update` 覆盖；配置加载优先读 `hermes-mem0.json`，缺失时回退兼容 `mem0.json`，实现平滑迁移。若未来上游接纳，再 cherry-pick 提 PR。 |
| **D2** | **`mem0ai` SDK 版本基线** | A. 维持 `mem0ai>=2.0.10,<3`<br>B. 升级并验证 `2.2.x` | **Phase 1–2 保持 A，Phase 3（P2-8）实测评估 B**：确保核心 P0/P1 改造不引入额外上游变量；在验证 Qdrant BM25 hybrid search 时再评估是否需要 `2.2.x`。 |
| **D3** | **`on_pre_compress` 协议版本** | A. v1（仅尽最大努力后台执行）<br>B. v2 Checkpoint 协议（`PRE_COMPRESS_CHECKPOINT_API_VERSION = 2`） | **推荐 B**：当宿主传 `require_checkpoint=True` 时同步执行并 fail-closed；当 `require_checkpoint=False`（常规压缩）时走后台线程非阻塞执行，兼顾数据安全与对话流畅度。 |

---

## 3. 配置契约（`mem0.json` 扩展 Schema）

所有新增配置项均为可选，未配置时回退至安全默认值，100% 兼容现有 `mem0.json`。解析非法值（类型错误、越界）时记录 `warning` 并回退默认值，不阻断插件初始化。

| 配置键 | 类型 | 默认值 | 所属阶段 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| `sync_enabled` | `bool` | `true`（沿用） | 现有 | 是否开启每轮 `sync_turn` 自动抽取 |
| `sync_max_chars` | `int` | 自动推断（见 4.1.1） | P0-1 | 单条同步消息的最大字符数；`<= 0` 表示不截断 |
| `sync_allowed_contexts` | `list[str]` | `["primary"]` | P0-1 | 允许触发自动写入（`sync_turn`）的 `agent_context` 白名单 |
| `sync_filter_enabled` | `bool` | `true` | P0-1 | 是否启用寒暄/纯确认/纯命令噪声过滤 |
| `sync_dedup_threshold` | `float` | `0.85` | P0-1 | 同轮显式 `mem0_add` 后的自动同步去重相似度阈值（`0` 关闭） |
| `prefetch_top_k` | `int` | `10` | P0-2 | `prefetch` 向后端请求的候选条数上限（`1..50`） |
| `prefetch_min_score` | `float` | `0.35` | P0-2 | `prefetch` 注入的最低相关性分数阈值（`0.0..1.0`） |
| `prefetch_max_tokens` | `int` | `1800` | P0-2 | `prefetch` 注入上下文的估算 Token 预算上限（`<= 0` 不限） |
| `prefetch_low_context_tokens` | `int` | `4000` | P0-2 | `remaining_tokens` 低于此值时自动缩减召回预算 |
| `prefetch_skip_tokens` | `int` | `1500` | P0-2 | `remaining_tokens` 低于此值时直接跳过本轮 `prefetch` |
| `pre_compress_enabled` | `bool` | `true` | P0-3 | 是否启用 `on_pre_compress()` 压缩前记忆沉淀（独立于 `sync_enabled`） |
| `pre_compress_max_messages` | `int` | `40` | P0-3 | 单次压缩 checkpoint 最多抽取的有效对话消息条数 |
| `pre_compress_max_chars` | `int` | `12000` | P0-3 | 单次压缩 checkpoint 送入抽取的总字符上限 |
| `add_dedup_threshold` | `float` | `0.92` | P1-6 | `mem0_add` 写入前相似检测阈值（`<= 0` 关闭） |
| `workspace_boost` | `float` | `1.1` | P2-7 | 匹配当前 `agent_workspace` 时的召回排序加权系数（`1.0` 关闭） |
| `hybrid_search` | `bool` | `false` | P2-8 | 是否在 OSS Qdrant 模式下启用 BM25 + 向量混合检索 |

---

## 4. 详细功能规格

### 4.1 [P0-1] 重构 `sync_turn`：截断策略、上下文隔离、捕获过滤与同轮去重

#### 4.1.1 Embedder 感知的默认截断长度
- **现状问题**：`_SYNC_MSG_MAX_CHARS = 450` 为 512-token 小模型硬编码，对 `bge-m3`（8192 tokens）等现代模型截断过严。
- **规格**：
  1. 若配置中显式指定了 `sync_max_chars`，优先采用该值。
  2. 未显式指定时，根据 `oss.embedder.config.model`（或 platform/self-hosted 模式）自动选择默认上限：
     - 已知 512-token 小模型（如匹配 `bge-small`、`bge-base`、`minilm`、`e5-small`）：默认 `450`；
     - 其余现代长上下文模型（如 `bge-m3`、`text-embedding-3-*`、`jina-embeddings-v3`、`nomic-embed`、`qwen3-embedding`）以及 `platform` / `self-hosted` 模式：默认 `3000`。
  3. 仍沿用 `_truncate_for_sync()` 按中英文句末标点截断的逻辑，保证语句完整。

#### 4.1.2 `agent_context` 写入隔离
- **宿主输入**：`initialize(self, session_id: str, **kwargs)` 会收到 `agent_context`（取值 `"primary" | "subagent" | "cron" | "flush"`，缺失时默认 `"primary"`）。
- **规格**：
  1. 在实例上保存 `self._agent_context = str(kwargs.get("agent_context") or "primary").strip().lower()`。
  2. `sync_turn()` 入口检查 `self._agent_context in self._sync_allowed_contexts`（默认仅 `{"primary"}`）；不满足时直接返回并记 `debug` 日志。
  3. **注意**：非 `primary` 上下文仍可正常读取（`prefetch` / `mem0_search`），仅隔离自动写入；显式工具调用不受此限制（若未来需要可另行配置）。

#### 4.1.3 低价值对话捕获过滤
- **规格**：新增纯函数 `_should_sync_turn(user_content: str, assistant_content: str) -> tuple[bool, str]`（返回 `(是否同步, 跳过原因)`），在 `sync_filter_enabled=True` 时执行：
  1. **空输入与宿主 trivial 规则**：复用 `agent.memory_provider.is_trivial_prompt(user_content)`；命中则跳过（原因 `trivial_prompt`）。
  2. **中文短确认/寒暄扩展**：匹配纯确认或寒暄词（如 `好的`、`收到`、`明白`、`行`、`嗯`、`可以`、`谢谢`、`感谢`、`继续`、`没问题`、`了解`、`ok`、`got it` 等，允许附带标点与空格），命中则跳过（原因 `trivial_ack_zh`）。
  3. **过短无效输入**：去除空白与标点后，若 `user_content` 长度 `< 6` 且不含数字/专有名词，跳过（原因 `too_short`）。
  4. **纯命令/纯日志噪声**：若 `user_content` 剥离 fenced code block（```` ```...``` ````）后剩余自然语言文本 `< 10` 字符，且看起来是纯 shell 命令或报错栈粘贴（无陈述性上下文），跳过（原因 `code_or_log_only`）。
  5. **仅同步最终轮次文本**：`sync_turn` 只接收 `user_content` 与最终 `assistant_content`，剥离 `<memory-context>...</memory-context>` 等宿主注入标签（防御性清理），防止自我回声污染。

#### 4.1.4 同轮显式 `mem0_add` 去重
- **现状问题**：Agent 在回合内已调用 `mem0_add` 写入某事实时，回合结束的 `sync_turn` 会再抽取一次。
- **规格**：
  1. 实例维护受 `_turn_state_lock` 保护的 `self._turn_added_texts: list[str]`。
  2. `on_turn_start()` 每次调用时清空 `self._turn_added_texts`。
  3. `_tool_add()` 成功写入后，将规范化后的 `content` 追加到 `self._turn_added_texts`。
  4. `sync_turn()` 执行前，若 `self._turn_added_texts` 非空：
     - 将规范化后的 `user_content` 与每条已显式写入文本做相似度评估（子串包含或字符 bigram Jaccard 相似度）；
     - 若最大相似度 `>= sync_dedup_threshold`（默认 `0.85`），跳过本轮自动同步并记录 `debug` 日志（原因 `covered_by_explicit_add`）。

#### 4.1.5 验收标准
- 开启 `sync_enabled: true` 后，1500 字中文对话不被 450 字截断。
- `agent_context` 为 `cron` / `subagent` / `flush` 时，`sync_turn` 0 写入。
- “好的”、“谢谢”、“继续”等寒暄与纯日志粘贴不触发 `backend.add()`。
- 单轮内先调 `mem0_add("我偏好使用 uv 管理 Python 环境")` 再触发 `sync_turn`，不会向后端重复写入该事实。

---

### 4.2 [P0-2] `prefetch` 分数阈值过滤与 Token 预算控制

#### 4.2.1 剩余上下文预算感知
- **宿主输入**：`on_turn_start(self, turn_number: int, message: str, **kwargs)` 会传入 `remaining_tokens: Optional[int]`。
- **规格**：
  1. 在 `on_turn_start` 中捕获 `remaining_tokens`（仅用于本轮 `_start_prefetch`，不跨轮复用）。
  2. 计算本轮有效 Token 预算 `effective_budget = self._compute_prefetch_budget(remaining_tokens)`：
     - 若 `remaining_tokens is not None` 且 `remaining_tokens < self._prefetch_skip_tokens`（默认 `1500`）：返回 `0`（跳过本轮召回）。
     - 若 `remaining_tokens is not None` 且 `remaining_tokens < self._prefetch_low_context_tokens`（默认 `4000`）：`base = self._prefetch_max_tokens // 2 if self._prefetch_max_tokens > 0 else remaining_tokens // 4`，返回 `max(200, min(base, remaining_tokens // 4))`。
     - 否则返回 `self._prefetch_max_tokens`（若 `<= 0` 表示不限制）。

#### 4.2.2 分数过滤与 Token 截断
- **规格**：
  1. `_start_prefetch` 调用 `_search(search_query, top_k=self._prefetch_top_k, rerank=self._rerank_default, backend=backend)`。
  2. **分数过滤**：
     - 对每条返回结果读取 `raw_score = r.get("score")`；
     - 若 `raw_score is not None` 且 `float(raw_score) < self._prefetch_min_score`：丢弃；
     - 若后端未返回 `score` 字段（`raw_score is None`）：保留并记 debug 日志，避免平台兼容回退。
  3. **排序**：按最终排序分（默认 `raw_score`，启用 P2-7 时为加权分）降序排列。
  4. **Token 预算裁剪**：
     - 使用零依赖启发式估算函数 `_estimate_tokens(text: str) -> int`：`ceil(cjk_count * 1.5 + non_cjk_count / 4)`；
     - 扣除标题 `## Mem0 Memory\n` 的固定开销后，按顺序累加 `- {memory}\n`，遇到会超出 `effective_budget` 的条目即停止（若第一条即超预算，仍截断至预算内或跳过，确保总注入量严格 `<= effective_budget`）。
  5. 若过滤后无条目，注入空字符串 `""`。

#### 4.2.3 验收标准
- 无关查询（所有候选 `score < prefetch_min_score`）返回 `""`，不注入上下文。
- 传入 10 条超长记忆时，注入文本估算 Token 严格不超过 `prefetch_max_tokens`。
- `remaining_tokens=1000` 时跳过召回；`remaining_tokens=3000` 时预算自动减半。

---

### 4.3 [P0-3] 接入 `on_pre_compress()` 压缩前记忆 Checkpoint

#### 4.3.1 协议与签名
- 类属性：`pre_compress_checkpoint_api_version = PRE_COMPRESS_CHECKPOINT_API_VERSION`（值为 `2`，从 `agent.memory_provider` 导入）。
- 方法签名：
  ```python
  def on_pre_compress(
      self,
      messages: list[dict[str, Any]],
      *,
      require_checkpoint: bool = False,
  ) -> str:
  ```
- **独立开关**：由 `pre_compress_enabled`（默认 `true`）控制，不受 `sync_enabled: false` 影响。即使关闭每轮同步，长会话触发压缩时仍会沉淀记忆。

#### 4.3.2 消息抽取与清洗规则
宿主 `MemoryManager.on_pre_compress()` 在调用插件前已完成敏感信息脱敏（`_redact_for_provider`）与隐藏展示数据清理，并在 v2 模式下优先传入规范化的 `evidence_messages`。插件侧执行以下步骤：
1. 仅保留 `role in ("user", "assistant")` 且文本内容非空的消息（若 `content` 为多模态 list，仅提取 `type == "text"` 片段）。
2. 过滤掉 `user` 侧命中 `is_trivial_prompt` 或纯确认短句的孤立消息，以及 `<memory-context>` 注入块。
3. 截取最近 `pre_compress_max_messages` 条（默认 `40`），且从末尾向前累加总字符数不超过 `pre_compress_max_chars`（默认 `12000`），保持时间正序。
4. 若清洗后无有效消息，直接返回 `""`。

#### 4.3.3 执行与容错模式
- **当 `require_checkpoint=True`（严格检查点模式）**：
  - 若 `self._backend is None` 或断路器开启：直接抛出 `RuntimeError`（fail-closed，通知宿主保留未压缩上下文）。
  - 同步调用 `self._add(cleaned_messages, infer=True, extra_metadata={"source": "pre_compress"})`，失败时记录失败并向外传播异常。
- **当 `require_checkpoint=False`（常规非阻塞模式）**：
  - 若 `not self._pre_compress_enabled`、`self._backend is None` 或断路器开启：直接返回 `""`。
  - 通过 `spawn_context_thread(..., name="mem0-pre-compress")` 在后台执行抽取（受 `_sync_lock` 或独立 `_compress_thread` 管理，并在 `shutdown()` 中等待排空），不阻塞当前对话。
- **返回值**：返回 `""`（不向压缩摘要 prompt 注入冗余文本）。

#### 4.3.4 验收标准
- `sync_enabled: false` 且 `pre_compress_enabled: true` 时，触发 `on_pre_compress` 能将待压缩对话中的有效决策/偏好写入 Mem0，且常规模式下调用耗时 `< 50ms`（非阻塞）。
- `require_checkpoint=True` 且后端不可用时抛出异常，满足宿主 v2 fail-closed 契约。

---

### 4.4 [P1-4] 实现 `recall_status()` 与补齐诊断工具

#### 4.4.1 `recall_status()` 实现
- 实例维护 `self._last_recall_count: int = 0`（受 `_prefetch_lock` 保护）。
- 在 `prefetch()` 返回前**无条件更新** `self._last_recall_count`：
  - 若本轮跳过（低预算、断路器、超时未完成、过滤后为空）：置为 `0`；
  - 若本轮成功注入 `n` 条记忆：置为 `n`。
- 实现：
  ```python
  def recall_status(self) -> RecallStatus | None:
      with self._prefetch_lock:
          count = self._last_recall_count
      return RecallStatus(provider_label="Mem0", count=count) if count > 0 else None
  ```
- **硬性要求**：绝不返回上一轮的陈旧计数。

#### 4.4.2 `Mem0Backend` 抽象层扩展
在 `_backend.py` 中为 `Mem0Backend` 增加两个默认方法（三端分别实现）：
1. `list_memories(self, *, user_id: str, limit: int = 20, offset: int = 0) -> dict`：
   - 返回统一结构：`{"results": list[dict], "total": int | None}`。
   - **OSSBackend**：调用 `self._call("get_all", user_id=user_id, limit=limit + offset)`（或原生支持分页参数时透传）后切片；若底层是 Qdrant 可优先读取 `collection_count`。
   - **SelfHostedBackend**：`GET /memories?user_id=...` 后切片。
   - **PlatformBackend**：调用 `self._client.get_all(filters={"user_id": user_id}, page=..., page_size=...)`（兼容 `mem0ai` 版本签名差异）。
2. `health_stats(self, *, user_id: str) -> dict`：
   - 返回只读运行态：`{"backend_ok": bool, "collection": str | None, "total_memories": int | None, "error": str | None}`。
   - **OSSBackend (Qdrant)**：通过 Qdrant client `count` / `get_collection` 获取集合条数与连通性；不暴露 `api_key`。
   - **Platform / SelfHosted**：执行轻量探活或 `list_memories(limit=1)` 验证连通性。

#### 4.4.3 新增工具 Schema 与行为
1. **`mem0_status`**（无必填参数，只读，不触发断路器计数）：
   - 返回 JSON：
     ```json
     {
       "mode": "oss",
       "user_id": "<redacted or configured id>",
       "agent_id": "hermes",
       "agent_context": "primary",
       "backend_ok": true,
       "collection": "mem0",
       "total_memories": 150,
       "breaker": {"state": "closed", "consecutive_failures": 0, "cooldown_remaining_secs": 0},
       "sync_enabled": false,
       "pre_compress_enabled": true,
       "last_recall": {"count": 3, "timestamp": "2026-12-08T00:00:00Z"},
       "last_sync": {"status": "skipped_disabled", "timestamp": null}
     }
     ```
   - **安全要求**：返回值严禁包含 `api_key`、完整认证 header 或带凭据的连接串。
2. **`mem0_list`**（参数：`limit` 默认 `20` 范围 `1..100`；`offset` 默认 `0` 范围 `>= 0`）：
   - 返回 JSON：`{"results": [{"id", "memory", "created_at", "updated_at", "metadata"}], "count": n, "offset": offset, "total": total}`。

#### 4.4.4 验收标准
- `prefetch()` 命中 3 条时 `recall_status()` 返回 `RecallStatus(provider_label="Mem0", count=3)`；下一轮未命中时立即返回 `None`。
- `mem0_status` 在断路器打开或后端宕机时仍可返回可读诊断 JSON（不报错崩溃），且输出不含任何密钥字符串。
- `mem0_list(limit=10, offset=0)` 正确分页返回记忆列表。

---

### 4.5 [P1-5] 轻量级记忆治理命令（`maintain`）

#### 4.5.1 运行形态
- 提供独立可调用模块（如 `hermes_mem0.maintain`，并支持通过 `python -m ...` 或 Hermes CLI 扩展命令 `hermes memory maintain` 调用），便于用户手动执行或配置 cron 定期巡检。
- 不依赖 GUI，默认**只读预览（dry-run）**。

#### 4.5.2 三阶段治理流水线
1. **阶段 1：精确规范化去重（零 LLM 成本）**
   - 对每条记忆文本做规范化：`unicodedata.normalize("NFC", text).strip().lower()`，折叠连续空白并剥离末尾冗余标点。
   - 规范化后完全相同的条目归为一组：保留 `updated_at` / `created_at` 最新的一条（`keep`），其余标记 `delete`（原因：`exact_duplicate`）。
2. **阶段 2：向量聚类与冲突/合并建议**
   - 从 Qdrant（OSS 模式）直接拉取剩余记忆的 payload + dense vector（其他模式若无原始向量则跳过阶段 2 并提示）。
   - 使用单链/余弦阈值聚类（默认 `cluster_threshold = 0.88`，单簇上限 `10` 条）找出高度相似或潜在矛盾的记忆组。
   - 对每个大小 `>= 2` 的簇，调用配置好的轻量 LLM，要求输出严格 JSON 动作列表：
     - `keep`：`{"action": "keep", "id": "..."}`
     - `delete`：`{"action": "delete", "id": "...", "reason": "..."}`
     - `merge`：`{"action": "merge", "keep_id": "...", "delete_ids": [...], "merged_text": "...", "reason": "..."}`
3. **阶段 3：预览报告与安全执行**
   - 默认 `--dry-run`：在终端输出结构化 Markdown 预览表（展示原文本、建议动作、合并后文本与理由），也可通过 `--report <path>` 导出。
   - 仅在显式传入 `--apply`（可选 `--yes` 跳过交互确认）时执行：
     1. 执行前自动将涉及变更的所有原始记忆导出快照至 `$HERMES_HOME/backups/mem0-maintain-<YYYYMMDD-HHMMSS>.json`；
     2. 按计划执行 `update` / `delete`，任何单条失败记录错误但不中断其余操作，最后输出执行摘要。

#### 4.5.3 验收标准
- `--dry-run` 模式下对测试集合 0 写入，清晰列出精确重复项与语义冲突/合并建议。
- `--apply` 执行前必定生成可回滚快照文件；执行后重复条目被清理，保留记忆语义完整。

---

### 4.6 [P1-6] `mem0_add` 写入前相似检测与可选 `infer`

#### 4.6.1 工具 Schema 扩展
`mem0_add` 参数更新（向后兼容）：
- `content` (`string`, required)：待写入事实。
- `infer` (`boolean`, optional, default `false`)：是否启用 Mem0 服务端 LLM 抽取与自动合并（默认 `false` 原样写入）。
- `force` (`boolean`, optional, default `false`)：设为 `true` 时跳过写入前相似检测，强制写入。

#### 4.6.2 执行逻辑
1. 当 `infer=False`、`force=False` 且 `self._add_dedup_threshold > 0` 时：
   - 调用一次轻量 `self._search(content, top_k=3, rerank=False)`；
   - 筛选 `score >= self._add_dedup_threshold`（默认 `0.92`）的候选条目；
   - 若存在命中，**不执行写入**，返回：
     ```json
     {
       "result": "Skipped: highly similar memory already exists. Use mem0_update to revise it in place, or call mem0_add with force=true to store anyway.",
       "skipped": true,
       "similar_memories": [
         {"id": "...", "memory": "...", "score": 0.95}
       ]
     }
     ```
2. 若前置 `search` 抛异常：记录 `warning` 并降级继续执行写入（不因查重失败阻断用户显式保存）。
3. 否则正常调用 `self._add([{"role": "user", "content": content}], infer=infer)`。

#### 4.6.3 验收标准
- 连续两次 `mem0_add` 写入高度近似事实，第二次返回 `skipped: true` 及已有 `memory_id`，引导模型改用 `mem0_update`。
- 传入 `force=true` 或 `infer=true` 时按预期写入。

---

### 4.7 [P2-7] 利用 `agent_workspace` 做轻度作用域加权

#### 4.7.1 工作区规范化
- `initialize()` 读取 `kwargs.get("agent_workspace")`。
- 规范化规则 `_normalize_workspace(path_str: str | None) -> str`：
  - 若为空、用户主目录（`~`）或根目录（`/`）：返回 `""`（不标记工作区）。
  - 若目录位于 Git 仓库内：取仓库根目录名（`git_root.name`）；否则取 `Path(path_str).resolve().name`。
  - 统一转为小写、限制长度 `<= 64` 字符。

#### 4.7.2 写入与召回加权
- **写入**：`_add()` 构造 `metadata` 时，若 `self._workspace` 非空，写入 `metadata["workspace"] = self._workspace`。
- **召回**：
  - 查询过滤条件**仍保持** `filters={"user_id": self._user_id}`，不硬隔离个人记忆。
  - 在 `prefetch`（及 `mem0_search` 排序阶段）：
    1. 先用原始 `raw_score` 执行 `prefetch_min_score` 阈值过滤（防止低分噪声因加权越过阈值）；
    2. 对通过阈值且 `r.get("metadata", {}).get("workspace") == self._workspace` 的条目，计算排序分 `rank_score = raw_score * self._workspace_boost`（默认 `1.1`）；
    3. 按 `rank_score` 降序排列。

#### 4.7.3 验收标准
- 在工程 A 中写入的记忆携带 `metadata.workspace = "<project-a>"`。
- 在工程 A 中检索时，同相关性下工程 A 的记忆排在工程 B 之前；但工程 B 与全局个人记忆仍可被正常召回。

---

### 4.8 [P2-8] 启用并验证 Qdrant BM25 混合检索

#### 4.8.1 调研与适配步骤
1. 检查当前 `mem0ai 2.0.10`（及 `2.2.x`）的 `mem0.vector_stores.qdrant.Qdrant` 源码，确认：
   - `QdrantConfig` 是否支持 `hybrid_search` / `sparse_vector` 参数；
   - 查询路径如何生成 BM25 sparse vector 并调用 Qdrant `query_points` + RRF 融合。
2. 若 `mem0ai` 原生支持：在 `OSSBackend` 初始化 `vector_store.config` 时，当 `hybrid_search: true` 时透传对应配置。
3. 若 `2.0.10` 原生未打通而 `2.2.x` 已修复：验证 Hermes venv 兼容性后升级 `mem0ai` 下界（关联决策 D2）。

#### 4.8.2 基准评测与验收标准
- 在隔离测试集合写入 `>= 30` 条测试记忆（涵盖精确命令名、人名、项目代号、错误码及自然语言偏好）。
- 构建 `>= 15` 条评测查询（一半精确关键词，一半纯语义），对比 `hybrid_search=false` 与 `hybrid_search=true` 的 Top-5 召回率（Recall@5）与平均延迟。
- 验收标准：精确关键词查询 Recall@5 有明显提升，纯语义查询无明显退化，单次检索 P95 延迟 `< 500ms`。

---

## 5. 测试与验证计划

### 5.1 单元测试（无需外部服务，Mock `Mem0Backend`）
| 模块 | 覆盖场景 |
| :--- | :--- |
| `test_sync_turn.py` | Embedder 默认截断推断；`agent_context` 白名单隔离；中英文 trivial/纯命令过滤；同轮显式 `mem0_add` 去重；`<memory-context>` 剥离 |
| `test_prefetch.py` | `prefetch_min_score` 过滤；无 `score` 字段兜底；Token 预算截断；`remaining_tokens` 减半与跳过；`workspace_boost` 重排但不抬升阈值 |
| `test_pre_compress.py` | `sync_enabled=False` 下正常触发；v2 `require_checkpoint=True` fail-closed 抛错；`False` 非阻塞后台执行；空/全 trivial 消息跳过 |
| `test_observability.py` | `recall_status()` 命中与清零（无陈旧残留）；`mem0_status` 正常/断路器/宕机三态与脱敏检查；`mem0_list` 分页边界 |
| `test_add_dedup.py` | 高相似拦截返回 `similar_memories`；`force=true` / `infer=true` 放行；前置 `search` 异常降级放行 |
| `test_maintain.py` | NFC+空白规范化去重；聚类分组；LLM JSON 建议解析；`--dry-run` 0 写入；`--apply` 前强制快照 |

### 5.2 集成测试（隔离 Qdrant 测试集合 `mem0_test` + 测试 `user_id`）
- 使用独立 `user_id="hermes-mem0-test-suite"` 与独立 Qdrant `collection_name="mem0_test"`，每次测试结束清理测试集合。
- 端到端验证：
  1. 真实 `bge-m3` 向量分布下 `prefetch_min_score=0.35` 的合理性校准；
  2. 长对话 `sync_turn` 与 `on_pre_compress` 真实写入；
  3. `mem0_status` / `mem0_list` 对 Qdrant 集合条数的真实查询；
  4. `maintain --dry-run` 真实聚类与 LLM 建议输出；
  5. BM25 混合检索基准对比（Phase 3）。

---

## 6. 分阶段实施路线图

| 阶段 | 范围 | 产出与退出条件 |
| :--- | :--- | :--- |
| **Phase 0：准备与基线** | 确认 D1–D3；初始化项目骨架（`pyproject.toml`、`plugin.yaml`、测试基座）；复制上游 `mem0` v1.3.0 基线代码并跑通原测试 | 仓库结构就绪，原基线测试全绿，隔离测试配置验证通过 |
| **Phase 1：P0 核心短板** | P0-1 `sync_turn` 重构、P0-2 `prefetch` 阈值与预算、P0-3 `on_pre_compress()` | 对应单元与集成测试全绿；实测 `bge-m3` 分数分布确认默认阈值 |
| **Phase 2：P1 可观测与治理** | P1-4 `recall_status` + `mem0_status`/`mem0_list`、P1-5 `maintain` 命令、P1-6 `mem0_add` 相似检测 | 界面显示确定性命中提示；诊断工具脱敏通过；`maintain --dry-run` 在副本集合验证通过 |
| **Phase 3：P2 进阶增强** | P2-7 `agent_workspace` 加权、P2-8 Qdrant BM25 混合检索验证与接入 | 工作区加权测试通过；BM25 基准报告确认收益后合入 |

---

## 7. 风险与缓解

1. **`bge-m3` 余弦分数分布偏移**：不同 embedding 模型的余弦分数区间差异较大，`0.35` 可能偏松或偏严。**缓解**：Phase 1 集成测试阶段在真实样本上抽样统计相关/不相关查询的分数分位数，校准 `prefetch_min_score` 与 `add_dedup_threshold` 默认值。
2. **多进程 / 本地 Qdrant 锁竞争**：本地文件 Qdrant 不支持多进程并发，但当前本机已采用独立 Qdrant Server（HTTP `6333`），天然支持多进程并发。**缓解**：`maintain` 命令在本地文件 Qdrant 模式下提示需先停止 Hermes 会话，Server 模式下可直接运行。
3. **LLM 维护建议误删**：`maintain` 阶段 2 依赖轻量 LLM 判定冲突与合并，存在误判风险。**缓解**：默认 `--dry-run` 人工审阅 + `--apply` 执行前自动生成 JSON 快照，确保可一键恢复。
