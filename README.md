# MockInterview Pro

> 基于 LangGraph 的智能模拟面试官 Agent —— 不止是问答，更是深度评估

---

## 项目简介

MockInterview Pro 是一个基于大语言模型的综合型 AI Agent。它不仅能与用户进行多轮模拟面试，还能根据用户的回答**动态调整提问策略**（深度追问或提示降维引导），在算法环节自动执行**代码判题**，并在面试结束后结合用户的"历史薄弱点"生成深度的**复盘报告**。

### 核心亮点

| 特性 | 说明 |
|------|------|
| **智能路由** | 回答合格换题、回答浅显深度追问（probe）、回答不佳提示降维引导（hint）、需要验证调用工具（tools） |
| **RAG 增强** | 追问环节实时检索知识库，生成有针对性的深度问题 |
| **工具集成** | Python 代码沙箱执行（AST 安全检查 + 超时 + 输出截断）+ Tavily 联网搜索验证 |
| **双轨记忆** | 短期对话上下文（SqliteSaver）+ 长期薄弱点追踪（PostgreSQL / 本地 JSON 降级） |
| **断点续传** | 未完成面试自动记录会话元数据，刷新或重启后可继续作答 |
| **长对话摘要** | 超过阈值自动压缩早期问答，注入追问与复盘上下文 |
| **可配置面试** | 题数（3~8）、难度、面试风格、单题最大追问次数均可在界面设置 |
| **复盘报告** | 面试结束生成含固定维度量化评分的 Markdown 报告，支持一键下载 |
| **双模式** | CLI 调试模式（多行 JD / 文件路径 / 可选简历）+ Streamlit Web UI |

---

## 系统架构

### LangGraph 状态机流转

```mermaid
graph TD
    A[START: 用户输入 JD/简历] --> B(Init: 解析 JD, 生成面试计划)
    B --> C(Ask: 提出问题)
    C --> D{interrupt: 等待候选人回答}
    D --> E(Evaluate: 结构化评估)
    E -->|回答合格| F(Ask: 下一题)
    E -->|回答浅显| G(Probe: RAG检索+深度追问)
    E -->|回答不佳/表示不会| H(Hint: 提示与降维引导)
    E -->|需要工具验证| T(Tools: 执行代码/联网搜索)
    E -->|面试完成| R(Review: 生成复盘报告)
    G --> D
    H --> D
    T --> E
    F --> D
    R --> S[END]
```

### 项目目录结构

```
MockInterview-Pro/
│
├── main.py                     # CLI 主入口
├── docker-compose.yml          # 一键启动 PostgreSQL + Milvus（Ollama 接入说明见文件注释）
├── .example.env                # 环境变量示例
├── .gitignore                  # Git 忽略规则
├── pyproject.toml              # 项目依赖（Python >= 3.11）
├── README.md                   # 本文件
│
├── app/                        # 核心业务代码
│   ├── __init__.py
│   ├── config.py               # 全局配置（懒加载 LLM / Embeddings / Milvus）
│   ├── logger.py               # 统一日志配置
│   ├── state.py                # InterviewState TypedDict
│   ├── graph.py                # LangGraph 图编排（节点、边、条件路由）与 CLI
│   │
│   ├── prompts/                # Prompt 模板（与代码分离）
│   │   ├── init_prompt.py
│   │   ├── evaluate_prompt.py  # 评估 Schema + Prompt
│   │   ├── probe_prompt.py     # 深度追问 Prompt
│   │   ├── hint_prompt.py      # 提示与降维引导 Prompt
│   │   └── review_prompt.py    # 复盘报告 Prompt（含量化评分维度）
│   │
│   ├── nodes/                  # LangGraph 节点逻辑
│   │   ├── init_node.py        # JD 解析 → 面试计划 / 提问
│   │   ├── evaluate_node.py    # 回答评估 → 路由决策
│   │   ├── probe_node.py       # 深度追问（RAG 增强 + 摘要上下文）
│   │   ├── hint_node.py        # 提示与降维引导
│   │   └── review_node.py      # 复盘报告生成
│   │
│   ├── tools/                  # 工具调用
│   │   ├── code_executor.py    # Python 沙箱执行（AST 检查 + 隔离模式）
│   │   ├── web_search.py       # Tavily 联网搜索
│   │   └── rag_search.py       # Milvus 向量检索（格式化文本输出）
│   │
│   ├── rag/                    # RAG 知识库
│   │   ├── ingest.py           # 文档加载 → 切分 → 去重 → 向量化 → 入库
│   │   └── retriever.py        # 向量检索封装
│   │
│   ├── memory/                 # 记忆管理
│   │   ├── history_store.py    # PostgreSQL 面试历史记录（支持 user_id 隔离）
│   │   ├── long_term.py        # 跨会话长期薄弱点（PG 优先 + 本地 JSON 降级，按 user_id 隔离）
│   │   ├── session_store.py    # SQLite 会话元数据（断点续传）
│   │   └── summarizer.py       # 长对话上下文摘要
│   │
│   └── ui/                     # Streamlit 前端
│       ├── streamlit_app.py    # 主程序（双栏输入、流式进度、断点续传、报告导出）
│       ├── components.py       # 自定义组件（侧边栏日志、文件上传 + RAG 同步、历史列表）
│       └── report_export.py    # 复盘报告导出工具
│
├── data/                       # 原始数据（RAG 知识源）
│   ├── jds/                    # 岗位描述 JD（3 份示例）
│   └── interviews/             # 面经/技术文档（2 份核心面经）
│
└── tests/                      # 单元测试
    ├── test_tools.py           # 代码沙箱（含安全逃逸用例）与联网搜索
    ├── test_rag.py             # RAG 入库去重、检索格式化与 Markdown 加载
    ├── test_graph.py           # 状态机流转、追问/提示路由、参数配置、CLI 辅助函数
    ├── test_memory.py          # 摘要、会话断点、HistoryStore SQL、多用户隔离
    └── test_report_export.py   # 复盘报告导出
```

---

## 技术栈

| 层级 | 技术 | 用途 |
|------|------|------|
| **核心框架** | LangChain + LangGraph | 状态机编排、节点通信、中断恢复 |
| **大语言模型** | DeepSeek Chat | 面试提问、回答评估、报告生成（失败自动重试） |
| **结构化输出** | Pydantic (`with_structured_output`) | 评估结果 Schema 强制解析 |
| **向量模型** | Qwen3-Embedding:8b (Ollama) | 文档向量化、相似度检索 |
| **向量数据库** | Milvus | RAG 知识库存储与检索 |
| **联网搜索** | Tavily API | 实时查证候选人提到的技术 |
| **代码执行** | 子进程隔离沙箱（AST 检查 + 5s 超时 + 白名单 + 输出截断） | 运行候选人提交的算法代码并防逃逸/死循环 |
| **短期记忆** | LangGraph `SqliteSaver`（降级 `InMemorySaver`） | 对话上下文持久化与断点续传 |
| **长期记忆** | PostgreSQL `HistoryStore` + 本地 JSON 降级 | 跨会话薄弱点追踪与复盘对比 |
| **前端 UI** | Streamlit（`graph.stream` 双模式流式输出） | 聊天界面、JD/简历双栏上传、Agent 日志面板、报告下载 |

---

## 快速开始

### 前置条件

- Python >= 3.11（当前开发环境为 3.14）
- Docker / Docker Compose（推荐，一键启动基础设施）
- Ollama（本地运行 Embedding 模型）
- （可选）PostgreSQL（长期记忆与历史记录）

### 1. 克隆与环境配置

```bash
git clone https://github.com/your-username/MockInterviewPro.git
cd MockInterviewPro

# 创建虚拟环境
python -m venv .venv

# Linux/Mac
source .venv/bin/activate
# Windows
.venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .example.env .env
```

编辑 `.env` 文件（完整变量见下方「配置参考」）：

```env
DEEPSEEK_API_KEY=sk-your-deepseek-api-key
TAVILY_API_KEY=tvly-your-tavily-api-key
CHAT_MODEL=deepseek-chat
EMBEDDING_MODEL=qwen3-embedding:8b
EMBEDDING_HOST=http://localhost:11434
MILVUS_URI=http://localhost:19530
POSTGRESQL_URL=postgresql://langchain_user:abcd1234@localhost:5432/mockinterview_pro?sslmode=disable
```

### 3. 一键启动基础设施

```bash
docker compose up -d
```

该命令会启动：

- `postgres`（端口 5432，自动初始化 `mockinterview_pro` 数据库）
- `milvus` standalone（端口 19530，依赖 etcd + minio）

Ollama 需单独启动（用于 Embedding 模型）：

```bash
# 方式 A：宿主机原生运行（推荐）
ollama pull qwen3-embedding:8b
ollama serve

# 方式 B：容器化运行，见 docker-compose.yml 底部注释
```

### 4. 构建 RAG 知识库（可选）

将岗位描述（JD）和面经文档放入 `data/` 目录，然后执行：

```bash
python -c "
from app.rag.ingest import RAGIngestor
ingestor = RAGIngestor(data_dir='data/jds', collection_name='interview_knowledge_base')
ingestor.run()
"
```

> 入库时会按分片内容 SHA-256 去重，重复执行不会产生重复分片。

### 5. 运行

#### CLI 模式（适合调试）

```bash
python main.py
```

交互流程：

```
请输入 JD（支持粘贴多行，输入 END 或单独空行结束；也可直接输入本地文件路径，如 data/jds/Python开发工程师.txt）：
[粘贴多行岗位描述，或输入 data/jds/Python开发工程师.txt]

请输入个人简历（可选，直接回车或输入 END 跳过；也可直接输入本地文件路径）：

面试官：你好，我已经读取你的岗位描述（JD），准备开始面试。
面试官：问题：请解释 Redis 的持久化机制有哪些？有什么区别？

候选人回答：
[输入你的回答...]

（输入 'quit' 退出面试）
```

面试正常结束后，若已配置 `POSTGRESQL_URL`，会话会自动写入 `HistoryStore`（写入失败仅记录 warning，不影响退出）。

#### Streamlit Web UI（适合展示）

```bash
streamlit run app/ui/streamlit_app.py
```

#### 运行单元测试

```bash
python -m unittest discover -s tests -v
```

### 6. 运行效果与界面说明

浏览器打开 `http://localhost:8501`，界面包含：

- **欢迎页双栏输入**：支持分别上传/粘贴 **岗位描述 (JD)** 与 **个人简历（可选）**，支持一键将文档同步入库到 RAG 知识库
- **继续未完成的面试**：自动列出 SQLite 中未完成的会话，点击即可恢复聊天记录与状态继续作答
- **面试设置（默认折叠）**：可自定义题数（3~8）、难度（初级/中级/高级）、风格（标准/压力面/友好引导）与单题最大追问次数
- **主聊天区**：多轮面试对话 + 基于 `graph.stream` 的节点级进度与面向用户节点的打字机流式输出
- **复盘报告**：面试结束后展示含量化评分表格的报告，支持下载 `MockInterview_复盘报告_YYYYMMDD_HHMM.md`（历史记录查看界面同样支持下载）
- **侧边栏**：实时显示面试阶段、参数、进度、本场薄弱点、跨会话历史薄弱点记忆、**Agent 思考与工具调用日志** 以及历史面试记录列表

---

## 核心设计详解

### 1. LangGraph 状态机

```
State (InterviewState)
├── messages: Annotated[Sequence[BaseMessage], operator.add]  # 对话历史
├── interview_plan: list          # 面试问题列表
├── knowledge_points: list        # 知识点列表
├── current_question_index: int   # 当前问题索引
├── active_question: str          # 当前正在作答的具体问题（主问题/追问/提示引导）
├── current_stage: str            # 当前阶段
├── probe_count: int              # 当前题追问次数（probe + hint 共享）
├── weak_points: list             # 本场薄弱知识点
├── historical_weak_points: list  # 跨会话历史薄弱知识点
├── jd / resume: str              # 岗位描述 / 简历原文
├── route_decision: str           # 路由决策（ask/probe/hint/tools/review）
├── conversation_summary: str     # 长对话早期摘要
├── num_questions / difficulty / interview_style / max_probe_per_question  # 可配置参数
└── user_id: str                  # 多用户隔离预留字段
```

**节点流转逻辑：**

| 节点 | 输入 | 输出 | 说明 |
|------|------|------|------|
| `init` | JD / 简历 / 历史薄弱点 / 面试参数 | 面试计划 + 知识点 | 用 `with_structured_output` 解析 JD |
| `ask` | current_question_index | 面试问题 | 从 plan 中取出对应问题并更新 active_question |
| `evaluate` | 主问题 + 当前问题 + 回答 + 工具结果 | 评估结果 + 路由决策 | 结构化评估，决定下一跳；工具验证通过后才记录薄弱点 |
| `probe` | 问题 + 回答 + 薄弱点 + RAG + 摘要 | 深度追问 | 结合 RAG 检索生成针对性问题 |
| `hint` | 问题 + 回答 + 薄弱点 | 提示与降维引导 | 回答不佳时给出温和提示与更基础的引导问题 |
| `tools` | tool_name / tool_input | ToolMessage | 执行代码沙箱或联网搜索 |
| `review` | 全量对话 + 薄弱点 + 摘要 | 复盘报告 | Markdown 格式，含固定维度量化评分 |

**中断机制：**

```
interrupt_after=["ask", "probe", "hint"]
```

在提问、追问、提示引导后中断图执行，等待用户输入。用户输入通过 `update_state` 注入后继续执行。

### 2. 评估路由策略

```
evaluate 节点
    │
    ├── need_tool_call=True 且本轮未调工具  ──→  tools（执行后回到 evaluate 再判定）
    ├── is_correct=False 且 need_hint=True  ──→  hint（提示与降维引导）
    ├── need_deep_probe=True 或 is_correct=False ──→ probe（深度追问）
    ├── 达到单题最大追问次数（probe + hint） ──→  ask（下一题）/ review（复盘）
    └── 所有问题已问完                       ──→  review（复盘）
```

### 3. 双轨记忆系统

```
短期记忆（LangGraph SqliteSaver，降级 InMemorySaver）
    └── 持久化到 data/interview_checkpoints.db，支持中断恢复与断点续传
    └── 配合 InterviewSessionStore（data/interview_sessions.db）记录会话状态：
        in_progress / finished / aborted，UI 可列出未完成会话并继续作答

长期记忆（HistoryStore + 本地 JSON 降级）
    └── PostgreSQL interview_history 表（JSONB 存储消息与薄弱点，支持 user_id 隔离）
    └── 未配置或连接失败时降级到 data/weak_points_memory.json（按 user_id 分组）
    └── evaluate 节点在最终确认答错时追加 weak_points
    └── review 节点在报告中重点分析并持久化本场薄弱点

长对话摘要（app/memory/summarizer.py）
    └── 消息数 > 10 或总字符数 > 4000 时调用 LLM 压缩早期问答
    └── probe / review 注入「摘要 + 最近若干轮完整问答」，失败自动降级为字符截断
```

### 4. RAG 增强追问

```
probe 节点
    │
    ├── 1. 提取当前问题、候选人回答与知识点
    ├── 2. 调用 rag_search 检索知识库（返回带来源标注的干净文本）
    ├── 3. 构造 PROBE prompt（含 RAG 上下文与摘要）
    └── 4. LLM 生成针对性追问
```

---

## 工具调用说明

### Python 代码执行

```python
@app.tools.code_executor
def execute_python_code(code: str) -> Dict:
    """
    沙箱执行 Python 代码

    限制：
    - AST 静态检查：拦截 __class__/__base__/__subclasses__ 等 dunder 属性与 eval/exec/getattr/open 等危险调用
    - 受限内置函数与模块白名单（math/collections/heapq/re/json 等）
    - 子进程以 -I 隔离模式启动，5 秒超时终止
    - stdout / stderr 各限制 10,000 字符，避免无限输出撑爆内存
    """
```

适用于面试中要求候选人写算法题或代码片段的场景。

### 联网搜索

```python
@app.tools.web_search
def search_from_web(question: str) -> List:
    """
    使用 Tavily API 搜索技术话题

    适用于：
    - 验证候选人提到的开源项目
    - 查证最新技术动态
    - 补充面试官的知识储备
    """
```

---

## 配置参考

### 环境变量完整列表

| 变量名 | 必填 | 默认值 | 说明 |
|--------|------|--------|------|
| `DEEPSEEK_API_KEY` | 是 | - | DeepSeek API 密钥 |
| `TAVILY_API_KEY` | 否 | - | Tavily 搜索 API 密钥（未配置时联网搜索返回友好提示） |
| `CHAT_MODEL` | 否 | `deepseek-chat` | 大模型名称 |
| `EMBEDDING_MODEL` | 否 | `qwen3-embedding:8b` | Embedding 模型 |
| `EMBEDDING_HOST` | 否 | `http://localhost:11434` | Ollama 服务地址 |
| `MILVUS_URI` | 否 | `http://localhost:19530` | Milvus 服务地址 |
| `DB_NAME` | 否 | `mock_interview_pro` | Milvus 数据库名 |
| `COLLECTION_NAME` | 否 | `interview_knowledge_base` | Milvus 集合名 |
| `COLLECTION_DIMENSION` | 否 | `4096` | 向量维度 |
| `POSTGRESQL_URL` | 否 | - | PostgreSQL 连接串（不配置则降级本地 JSON） |
| `CHECKPOINT_DB_PATH` | 否 | `data/interview_checkpoints.db` | LangGraph SqliteSaver 持久化路径 |
| `SESSION_DB_PATH` | 否 | `data/interview_sessions.db` | 面试会话元数据 SQLite 路径 |
| `LONG_TERM_MEMORY_FILE` | 否 | `data/weak_points_memory.json` | 本地长期薄弱点记忆文件 |
| `DEFAULT_NUM_QUESTIONS` | 否 | `5` | 默认面试题数 |
| `DEFAULT_DIFFICULTY` | 否 | `中级` | 默认难度（初级/中级/高级） |
| `DEFAULT_INTERVIEW_STYLE` | 否 | `标准` | 默认风格（标准/压力面/友好引导） |
| `DEFAULT_MAX_PROBE_PER_QUESTION` | 否 | `2` | 默认单题最大追问次数（含提示引导） |
| `DEFAULT_USER_ID` | 否 | `default` | 默认用户标识（多用户隔离预留） |
| `LLM_MAX_RETRIES` | 否 | `3` | LLM 调用失败重试次数 |

### 结构化输出 Schema

```python
class EvaluationResult(BaseModel):
    """评估候选人回答"""
    is_correct: bool          # 回答是否基本正确
    need_deep_probe: bool     # 回答基本正确但偏浅显，是否需要深度追问
    need_hint: bool = False   # 回答完全答偏或表示不会，是否需要提示与降维引导
    need_tool_call: bool      # 是否需要调用工具
    tool_name: str            # 工具名称（execute_python_code / search_from_web）
    tool_input: str           # 提取后的纯代码或搜索关键词
    feedback: str             # 评价反馈

class EvaluateOutput(BaseModel):
    """JD 分析输出"""
    interview_plan: List[str]       # 核心问题列表
    knowledge_points: List[str]     # 对应知识点列表
```

---

## 开发路线图

| Phase | 内容 | 状态 |
|-------|------|------|
| **Phase 1** | 基础设施：State 定义、Graph 构建、CLI 交互闭环 | 已完成 |
| **Phase 2** | RAG 知识库：文档加载、向量化、动态检索追问 | 已完成 |
| **Phase 3** | 工具调用：代码执行、联网搜索、条件路由 | 已完成 |
| **Phase 4** | 记忆系统：短期/长期记忆、薄弱点追踪、复盘报告 | 已完成 |
| **Phase 5** | UI 封装：Streamlit 界面、文件上传、状态面板 | 已完成 |
| **Phase 6** | 完善与修复：hint 分支、断点续传、长对话摘要、可配置面试、报告导出、工程化与文档同步 | 已完成 |

---

## 贡献指南

1. Fork 本仓库
2. 创建特性分支：`git checkout -b feature/amazing-feature`
3. 提交改动：`git commit -m 'Add amazing feature'`
4. 推送分支：`git push origin feature/amazing-feature`
5. 发起 Pull Request

---

## License

MIT License
