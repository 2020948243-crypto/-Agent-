# 安心保 · 智能保险顾问 Agent

面向保险产品咨询、条款问答与方案推荐的智能顾问 Agent：基于 **LangGraph** 编排多工作流，**父子块 RAG** 检索条款原文并给出可溯源的 `[ref-xxx]` 引用，支持候选产品筛选与保险方案落库。

## 架构

```mermaid
flowchart LR
    U["React + Vite + AntD<br/>frontend (:5173)"] -->|"POST /api/v1/chat<br/>SSE + x-user-id"| API["FastAPI<br/>chat router (:8001)"]
    API --> CS["ChatService<br/>astream_events v3 + aiostream.merge"]
    CS --> ORCH["LangGraph 主图 orchestrator"]

    ORCH -->|"route_node: 寒暄正则 / LLM 结构化意图 + Command"| CH["chitchat 子图"]
    ORCH --> AD["insurance_advisor 子图<br/>create_agent + 3 tools"]
    ORCH --> FB["claim / human_handoff / fallback<br/>占位节点"]

    AD --> T1["query_candidate_products"]
    AD --> T2["query_product_clause"]
    AD --> T3["save_plan"]
    T2 --> RET["ParentChunkRetriever<br/>Milvus 混合检索 + 语义重排 → 回查父块"]
    T1 --> PG[("PostgreSQL 16<br/>products / parent_chunks<br/>insurance_plans / chat_threads")]
    T3 --> PG
    AD -. "thread 状态" .-> CP[("AsyncPostgresSaver")]
    ORCH -. "thread 状态" .-> CP
    CS -->|"message / additional_info / error / done"| U

    ING["scripts/ingest_rag.py<br/>MinerU 解析 → LLM 校正 Markdown → 父子块"] --> RET
    ING --> PG
    RET --> MIL[("Milvus 3.0<br/>dense + BM25 sparse")]
    EVAL["scripts/eval/*<br/>59 题评测集 + 检索/回答评测"] -.-> RET
```

**请求链路**：用户提问 → `route_node` 先做寒暄正则匹配，未命中则用 LLM 结构化输出 `RouteResult(intent, reason)`，通过 `Command(goto=...)` 跳到 `chitchat` / `recommendation_plan` / 占位节点；`recommendation_plan` 为 `create_agent` 子图，由模型自主调用工具；`ChatService` 用 LangGraph v3 事件流并发消费父图 token、子图 token 与子图 `custom` 事件（`additional_info`），实时推送 SSE；会话状态按 `thread_id` 由 `AsyncPostgresSaver` 持久化。

## 核心实现

- **多工作流路由**：正则规则优先处理寒暄（省 token、稳定），其余由 `with_structured_output(RouteResult)` 判定意图；意图识别异常落 `fallback`；记录 `previous_workflow` / `active_workflow` 支持多轮延续。
- **父子块 RAG**：MinerU 解析条款 PDF → LLM 校正 Markdown 标题层级 → `MarkdownHeaderTextSplitter` 按 h1–h4 切父块存 PostgreSQL（保留 `clause_name`、`section_path`），`RecursiveCharacterTextSplitter`（500/50）切子块存 Milvus，子块前置章节路径补充语义上下文。入库按 `product_id` 先删旧块再写新块，支持重复执行覆盖。
- **混合检索与重排**：Milvus 稠密向量（`qwen3-embedding:0.6b`, 1024 维）+ 中文 BM25 稀疏召回，`product_id` 表达式过滤，Milvus Function RERANK 做语义重排；命中子块后按 `parent_id` 去重、回查 PostgreSQL 父块补全上下文；检索结果按 `ref-001`… 编号，prompt 强制 `[ref-xxx]` 标注，前端渲染来源卡片。
- **工具调用与方案落库**：3 个 Agent 工具——`query_candidate_products`（险种/保费筛选）、`query_product_clause`（支持 `product_id` 校验、`product_name` 解析、多候选回问，避免模型瞎猜）、`save_plan`（Pydantic 约束 `items`，从 `RunnableConfig` 读取 `user_id`，服务层校验产品上架/去重，同事务写主表与子项）。挂 `ToolErrorMiddleware` 把工具异常转成 `ToolMessage` 让模型自纠，避免图崩溃与悬空 `tool_call`。
- **流式输出与异常兜底**：`astream_events(version="v3", transformers=[CustomTransformer])`，`aiostream.merge` 并发消费父图 `messages`、子图 `messages`/`extensions['custom']`、父图 `custom`；子图有独立流作用域，串行读会卡住 projection；异常时发 `error` SSE 事件后正常 `[done]`。
- **工程化**：`lifespan` 启动期完成数据库连通检查、Checkpointer 连接池（`min_size=1 / max_size=5`、`autocommit`、`dict_row`）与 Agent 单例初始化，并预加载 RAG 组件；删除会话时 `adelete_thread` 清理所有 namespace 的 checkpoint。

## 评测结果

**数据集**：[`agent-service/data/eval/qa_seed.jsonl`](agent-service/data/eval/qa_seed.jsonl)（59 题：40 `single_clause` / 9 `cross_clause` / 10 `no_answer`，覆盖 10 份条款 PDF；由 [`build_seed_dataset.py`](agent-service/scripts/eval/build_seed_dataset.py) 从原文生成并自动校验分节/关键词存在于原文，**属草稿种子集，尚未人工逐题校对**）。

### 1. 检索层对比（49 道可答题，`k=5, fetch_k=10`）

脚本：[`eval_retrieval.py`](agent-service/scripts/eval/eval_retrieval.py) · 原始结果：[`retrieval_eval.json`](agent-service/data/eval/retrieval_eval.json)

| 配置 | Recall@5 | 命中率 | MRR | 跨产品泄露率 | P50 (ms) | P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense_only` 纯向量 | 92.86% | 97.96% | 0.935 | 0% | 29.2 | 87.3 |
| `hybrid_rrf` 稠密 + BM25 + RRF | 96.94% | 100% | 0.915 | 0% | 34.1 | 53.6 |
| `hybrid_rerank` 混合 + 语义重排（线上配置） | **98.98%** | 100% | **1.000** | 0% | 482.2 | 950.1 |

按题型拆分的 Recall@5：

| 题型 | dense_only | hybrid_rrf | hybrid_rerank |
| --- | ---: | ---: | ---: |
| `single_clause`（40 题） | 100% | 100% | 100% |
| `cross_clause`（9 题） | 61.11% | 83.33% | **94.44%** |

**解读**：单条款题已饱和（父块粒度较粗，区分度有限）；差异集中在跨条款题——混合召回补关键词召回，语义重排再提升约 11 个百分点；重排延迟约为 `hybrid_rrf` 的 14 倍，是当前的主要取舍。`product_id` 过滤下泄露率为 0 是过滤器的必然结果，仅证明隔离生效。

### 2. 回答层评测（`hybrid_rerank` top-5 资料 → 大模型带引用作答）

脚本：[`eval_answers.py`](agent-service/scripts/eval/eval_answers.py) · 原始结果：[`answer_eval.json`](agent-service/data/eval/answer_eval.json)

| 指标 | 结果 |
| --- | ---: |
| 样本（可答 / 无答案） | 49 / 10 |
| 引用正确率（被引来源命中期望依据的比例，按题平均） | 93.20% |
| 引用命中率（至少引用一个正确依据） | 100% |
| 答案关键词覆盖率 / 全命中率（辅助指标） | 92.86% / 85.71% |
| 无答案拒答正确率（规则匹配） | 100% |
| 端到端 P50 / P95 | 1006.6 / 1787.9 ms |
| 其中：检索 P50 / P95 | 505.2 / 699.6 ms |
| 其中：LLM 作答 P50 / P95 | 501.6 / 1280.6 ms |

### 代表性问题及引用结果

完整演示见 [`demo_results.md`](agent-service/data/eval/demo_results.md)（脚本：[`demo_queries.py`](agent-service/scripts/eval/demo_queries.py)，复现命令见下）。

| 场景 | 问题 | 回答（节选） | 引用来源 |
| --- | --- | --- | --- |
| 单条款查询 | 签收合同后多少天内可以无损失退保？ | 签收之日起有 15 日犹豫期，此期间解除合同退还全部保险费 `[ref-001]` | `1.10 犹豫期`（期望依据） |
| 跨条款问题 | 在保单生效后生病，我不如实告知会怎样，公司多久不能解除？ | 故意/重大过失未告知的后果 `[ref-002]`；解除权自知道事由起超过 30 日不行使即消灭、合同成立超过 2 年不得解除 `[ref-001]` | `1.8 明确说明与如实告知`、`1.9 本公司合同解除权的限制`（均为期望依据） |
| 资料不足 | 这款分红险去年实际的分红收益率是多少？ | 条款中未提及去年实际分红收益率，无法确认；条款仅说明红利每年按实际经营状况确定且不保证 `[ref-002]` | `3.1 红利的分配`（补充说明） |

### 已知失败案例与局限（如实列出）

1. **跨条款检索仍可能漏第二份依据**：`Q035`（星相守 2 号：1 万免赔额连续未理赔最多能降多少）期望依据为「2.6 免赔额 + 保险计划表」，`hybrid_rerank` top-5 只命中前者，Recall@5 = 0.5；`Q017`、`Q053` 在 `hybrid_rrf` 下同样只命中一半依据。
2. **单条款题天花板**：40 道单条款题三种配置全部 100% 命中，无法体现配置差异；需要更多口语化/同义改写或更小的父块粒度来拉开区分度。
3. **无答案题同质化**：10 道无答案题全是「理赔率 / 分红收益率」类型，且 prompt 明确要求资料不足时说明未提及，100% 拒答正确率偏乐观；拒答判定目前是关键词规则（未提及/无法确认等），未接 LLM judge。
4. **引用与关键词指标是启发式代理**：引用正确率的「期望依据」只认期望小节/父块命中的来源，所以答案额外引用释义、补充条款（如 Q007 的「周岁」释义）会被记为不准确；关键词精确匹配存在「90日 vs 90天」、标注多带词（如 Q004 多标了「六个月」）等噪声，关键词指标仅作辅助。
5. **评测口径修正记录**：父子块只按 h1–h4 切分，h5/h6 子条款标题（如 `##### 1.5.1.2 中度疾病保险金`）留在父块正文里；初版 matcher 只看 `section_path` 造成 7 道误判，已修正为「`section_path` 或正文 Markdown 标题行包含期望小节」后重算。
6. **重排延迟未优化**：`hybrid_rerank` 检索 P50 482 ms / P95 950 ms，端到端 P95 1.79 s；尚未做候选裁剪、缓存或降级策略。
7. **功能缺口**：`claim` / `human_handoff` 为占位节点；方案确认的 `interrupt/resume` 未在后端实现（前端已预留 `event: interrupt` 解析）；历史消息接口只返回 `role/content`，刷新页面不会恢复引用卡片；鉴权目前用 `x-user-id` 请求头模拟，非 JWT；无 pytest 单测与 CI。

## 快速开始

### 环境要求

- Python **3.14** + [uv](https://docs.astral.sh/uv/)（`agent-service/pyproject.toml` 要求 `>=3.14`）
- Node.js 20+（前端 Vite 6）
- Docker Desktop（PostgreSQL 16 + Milvus 3.0 + etcd + MinIO + Attu）
- 本地 Ollama，拉取向量模型：`ollama pull qwen3-embedding:0.6b`
- DeepSeek API Key；建知识库还需要 MinerU Token
- 条款 PDF（**未入库**，因版权/体积原因）：放到 `agent-service/data/raw/kb/`，文件名需与数据库 `products.clause_name` 一致

### 启动步骤

```bash
# 1. 启动数据库与 Milvus（首次会执行 deploy/postgres/init/*.sql；修改 SQL 后需清数据卷重建）
docker compose -f deploy/docker-compose.yml up -d

# 2. 配置环境变量
cp agent-service/.env.example agent-service/.env
# 填写 DEEPSEEK_API_KEY、MINERU_TOKEN；本机 docker 用 127.0.0.1，
# 若用课程虚拟机，把 DB_HOST / MILVUS_HOST 改成虚拟机 IP

# 3. 安装后端依赖（在 agent-service 目录下）
cd agent-service
uv sync

# 4. （首次或重建知识库）条款入库：MinerU 解析 → LLM 校正 → 父/子块
#    需要先准备好 data/raw/kb/*.pdf 并配置 MINERU_TOKEN、Ollama 向量模型
uv run python scripts/ingest_rag.py

# 5. 启动后端
uv run python -m app.main
# 后端: http://127.0.0.1:8001  (健康检查 /health, Swagger /docs)

# 6. 启动前端（另开终端）
cd ../frontend
npm install
npm run dev
# 访问 http://localhost:5173 ，/api 代理到 127.0.0.1:8001
```

> 说明：`app/main.py` 在 Windows 下强制使用 `SelectorEventLoop`，因此后端请用 `uv run python -m app.main` 启动。
> 评测与演示脚本需要 PostgreSQL、Milvus、Ollama 与 DeepSeek 均可用。

### 复现评测与演示

```bash
cd agent-service

# （可选）重新生成 59 题种子评测集（会调用 DeepSeek，并校验分节/关键词在原文存在）
uv run python scripts/eval/build_seed_dataset.py

# 检索层：纯向量 / 混合+RRF / 混合+重排 对比
uv run python scripts/eval/eval_retrieval.py

# 回答层：引用正确率 / 拒答率 / 端到端延迟
uv run python scripts/eval/eval_answers.py

# 生成 README 用的三个代表性问题演示
uv run python scripts/eval/demo_queries.py
```

## 项目结构

```text
hm-insurance/
├── agent-service/                    # Python 后端（本仓库重点）
│   ├── app/
│   │   ├── agents/                   # 路由、主图/子图、工具、提示词
│   │   ├── rag/                      # 入库 pipeline、检索器、父块模型/仓储
│   │   ├── modules/                  # chat / chat_thread / product / plan
│   │   ├── infra/                    # 数据库连接池、checkpointer
│   │   └── core/                     # 配置、日志、异常
│   ├── scripts/
│   │   ├── ingest_rag.py             # 条款入库（MinerU → 父子块）
│   │   └── eval/                     # 评测集生成、检索评测、回答评测、演示脚本
│   ├── data/eval/                    # 评测集、评测结果 JSON、演示输出
│   ├── notebooks/                    # 学习与实验记录
│   └── .env.example
├── frontend/                         # React + Vite + AntD 前端
└── deploy/                           # docker-compose + PostgreSQL 初始化 SQL + Milvus 配置
```

## 个人贡献与取舍

项目基于课程 `hm-insurance` 提供的业务场景与基础工程骨架；以下部分由本人完成或改造（课程已有：业务库/部署 SQL、前端界面、RAG 入库基础流程与教程 notebook）：

- **工作流编排**：`intent_router`（正则寒暄 + LLM 结构化意图 + 异常 fallback）、`orchestrator`（主图、子图嵌套、`Command` 动态路由）、`chitchat` 子图、`insurance_advisor` 子图与 `ToolErrorMiddleware`。
- **工具与方案落库**：`query_product_clause` 的产品名解析/多候选回问/ID 校验与 `additional_info` 下发；`save_plan` 工具及 `app/modules/plan/`（入参 Pydantic 约束、`RunnableConfig` 读取 `user_id`、上架校验、去重、同事务写主从表）。
- **流式与异常处理**：排查并打通「子图 token / custom 事件不进父图流」的问题——v3 事件流三路 `astream.merge` 并发消费；SSE `message`/`additional_info`/`error`/`done` 协议与异常兜底；会话删除清理 checkpoint。
- **评测体系**：`scripts/eval/` 下 59 题种子集、三配置检索对比、回答层引用/拒答评测、代表性演示脚本与全部结果数据。

**主要技术取舍**

| 决策 | 取舍 |
| --- | --- |
| 父子块 RAG（父块 PG / 子块 Milvus） | 子块小、好召回；父块完整、给模型足够上下文；代价是检索后多一次 PG 批量回查与顺序组装 |
| `product_id` 硬过滤 | 杜绝相似产品条款串引用；代价是暂不支持跨产品对比问答（需要先确认单一产品） |
| 混合召回 + 语义重排 | 跨条款 Recall@5 61.1% → 94.4%；代价是检索 P50 从 34ms 涨到 482ms，尚未做重排候选裁剪/降级 |
| prompt 强制 `[ref-xxx]` + `additional_info` | 回答可溯源、前端可展示原文卡片；代价是模型偶尔多引相关补充条款（指标上按偏严口径计） |
| `ToolErrorMiddleware` + 参数校验 | 工具异常转 `ToolMessage` 让模型自纠，避免图崩溃/悬空 `tool_call`；代价是多一次模型修正调用 |
| `x-user-id` 请求头鉴权 | 开发/演示简单；生产需换 JWT 并从 token 解析用户（`pyproject` 已备 `pyjwt`） |
| 初始评测集用 LLM 生成 + 自动校验 | 启动成本低、可复现；但单条款题偏易、无答案题同质化，需扩题并人工审标注 |