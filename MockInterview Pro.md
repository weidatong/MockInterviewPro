这是一份为你量身定制的、可以直接复制到 Notion、Obsidian、语雀或任何 Markdown 编辑器中的项目开发文档。

文档采用了**敏捷开发的任务拆解模式**，你可以直接将其中的 `Task` 转化为你的待办事项（To-Do List）。

***

# 🚀 项目代号：MockInterview Pro (智能模拟面试官 Agent)

## 📑 1. 项目概述
**MockInterview Pro** 是一个基于大语言模型的综合型 AI Agent。它不仅能与用户进行多轮模拟面试，还能根据用户的回答动态调整提问策略（追问或提示），在算法环节自动执行代码判题，并在面试结束后结合用户的“历史薄弱点”生成深度的复盘报告。

**核心价值**：完美串联 LangChain、LangGraph、RAG、Tool Calling 和 Memory 五大核心技术，是证明你具备企业级 Agent 开发能力的绝佳作品集。

---

## 🛠️ 2. 技术栈与依赖
*   **核心框架**：`langchain`, `langgraph`, `langchain-community`
*   **大模型**：`langchain-openai` (推荐 GPT-4o-mini 练手) 或 `langchain-ollama` (本地部署 Qwen2.5)
*   **向量数据库**：`chromadb` (轻量级本地 RAG)
*   **外部工具**：
    *   `tavily-python` (联网搜索，用于查证候选人提到的技术)
    *   `langchain-experimental` (Python REPL，用于执行候选人代码)
*   **持久化/记忆**：`sqlite3` (用于 LangGraph Checkpointer 和长期记忆存储)
*   **前端 UI**：`streamlit` (快速构建 Web 交互界面)

---

## 🗺️ 3. 系统架构与状态机设计 (LangGraph)

本项目的灵魂在于 LangGraph 的状态流转。请在开发前理解以下工作流：

```mermaid
graph TD
    A[START: 用户上传 JD/简历] --> B(Interview_Init: 解析 JD, 生成面试计划)
    B --> C{Human-in-the-loop: 等待候选人回答}
    C --> D(Answer_Evaluator: 评估回答质量)
    
    D -->|回答优秀/需深挖| E(Depth_Probe: RAG检索高级知识, 追问)
    D -->|回答不佳| F(Hint_And_FollowUp: 给出提示, 降维提问)
    D -->|包含代码/需查证| G(Tool_Execution: 执行代码或联网搜索)
    
    E --> C
    F --> C
    G --> D
    
    D -->|面试轮次达标/计划问完| H(Final_Review: 结合长期记忆生成复盘报告)
    H --> I[END]
```

---

## 📅 4. 分阶段开发任务清单 (Task Breakdown)

> 💡 **建议**：在项目管理工具中建立 5 个 Epic/Phase，将以下 Task 逐一勾选。

### 🟢 Phase 1: 基础设施与状态机骨架 (预计耗时: 1天)
**目标**：跑通 LangGraph 基础流转与 Human-in-the-loop 中断机制。

*   [x] **Task 1.1**: 初始化 Python 虚拟环境，安装所有核心依赖 (`pip install langchain langgraph langchain-openai chromadb tavily-python streamlit`)。
*   [ ] **Task 1.2**: 定义 LangGraph 的 `State` (TypedDict)，包含 `messages`, `interview_plan`, `current_stage`, `weak_points`。
*   [ ] **Task 1.3**: 编写 `Interview_Init` 和 `Answer_Evaluator` 节点的基础逻辑（先用硬编码或简单的 LLM 调用代替）。
*   [ ] **Task 1.4**: 构建 StateGraph，添加节点和边。
*   [ ] **Task 1.5**: **核心难点**：配置 `interrupt_before=["wait_for_user"]`，实现图的中断。编写 CLI 循环代码，实现 `app.invoke()` -> 获取用户输入 -> `app.invoke(Command(resume=user_input))` 的交互闭环。
*   [ ] **Task 1.6**: **验收**：在终端中能够与 Agent 进行多轮一问一答，Agent 能根据预设逻辑决定继续提问或结束。

### 🟡 Phase 2: RAG 知识库构建与动态提问 (预计耗时: 1.5天)
**目标**：让 Agent 具备“读 JD 提问”的能力，摆脱通用大模型的泛泛而谈。

*   [ ] **Task 2.1**: 收集数据：准备 3 份真实的岗位 JD (如 Java后端、Python算法) 和 2 份面经 PDF/TXT。
*   [x] **Task 2.2**: 使用 LangChain `PyPDFLoader` / `TextLoader` 加载文档，使用 `RecursiveCharacterTextSplitter` 进行切分。
*   [x] **Task 2.3**: 使用 `Milvus` 构建本地向量数据库。
*   [ ] **Task 2.4**: 改造 `Interview_Init` 节点：让 LLM 读取 JD，生成一个包含 5 个核心问题的 `interview_plan` 列表，存入 State。
*   [ ] **Task 2.5**: 改造 `Depth_Probe` (追问) 节点：根据候选人上一轮的回答，提取关键词，调用 RAG 检索相关深层知识，生成更刁钻的追问。
*   [ ] **Task 2.6**: **验收**：上传一份“Redis 专家”的 JD，Agent 能够精准提出关于 Redis 集群、持久化机制的专业问题，而不是问“什么是 Redis”。

### 🟠 Phase 3: 工具调用 (Tool Calling) 集成 (预计耗时: 1.5天)
**目标**：赋予 Agent “查证”和“判题”的物理外挂。

*   [ ] **Task 3.1**: 定义 `execute_python_code` 工具：使用 `langchain_experimental` 的 Python REPL，限制执行时间，捕获 stdout 和 stderr。
*   [ ] **Task 3.2**: 定义 `search_tech_news` 工具：封装 Tavily API，用于搜索候选人提到的开源项目或新技术。
*   [ ] **Task 3.3**: 使用 `llm.bind_tools([tool1, tool2])` 将工具绑定到模型。
*   [ ] **Task 3.4**: 改造 `Answer_Evaluator` 节点：使用 `with_structured_output` 让 LLM 输出结构化的评估结果（包含：是否答对、是否需要调用工具、调用哪个工具）。
*   [ ] **Task 3.5**: 添加条件边 (Conditional Edge)：如果评估结果需要调用工具，路由到 `Tool_Execution` 节点；执行完毕后，将工具返回结果作为 `ToolMessage` 追加到 `messages` 中，重新路由回 `Answer_Evaluator`。
*   [ ] **Task 3.6**: **验收**：在面试中让候选人写一段“快速排序”代码，Agent 能自动调用代码工具运行并指出 Bug；让候选人谈谈“最新的 Rust 异步框架”，Agent 能调用搜索工具查证。

### 🔴 Phase 4: 记忆系统 (Memory) 与最终复盘 (预计耗时: 1天)
**目标**：让 Agent 拥有“教练”属性，记住用户的成长轨迹。

*   [ ] **Task 4.1**: 配置 LangGraph 短期记忆：使用 `SqliteSaver` 作为 Checkpointer，确保对话上下文不丢失。
*   [ ] **Task 4.2**: 设计长期记忆结构：在 State 中维护 `weak_points` (列表)。
*   [ ] **Task 4.3**: 在 `Answer_Evaluator` 中，如果判定候选人答错，将当前知识点（如“B+树原理”）追加到 `weak_points` 中。
*   [ ] **Task 4.4**: 实现 `Final_Review` 节点：面试结束时，Prompt 中注入 `weak_points` 列表，要求 LLM 生成一份 Markdown 格式的复盘报告，重点指出反复答错的薄弱点，并给出学习建议。
*   [ ] **Task 4.5**: **验收**：进行两次模拟面试，第二次面试时，Agent 能在开场白或复盘中体现出对候选人第一次面试薄弱点的记忆。

### 🟣 Phase 5: UI 封装与项目收尾 (预计耗时: 1天)
**目标**：将命令行程序包装成可展示的 Web 产品。

*   [ ] **Task 5.1**: 使用 Streamlit 搭建基础聊天界面 (`st.chat_message`, `st.chat_input`)。
*   [ ] **Task 5.2**: 增加侧边栏 (Sidebar)：实时展示 LangGraph 的“思考过程”（Thought）和“工具调用日志”（Action/Observation），这是展示 Agent 能力的核心亮点。
*   [ ] **Task 5.3**: 增加文件上传组件：允许用户在 UI 上直接上传 JD 和简历 PDF，触发 RAG 更新。
*   [ ] **Task 5.4**: 代码重构：提取公共函数，添加详细的 Docstring 和注释。
*   [ ] **Task 5.5**: 编写 `README.md`：包含项目简介、架构图、安装步骤、运行方法和效果截图。

---

## 💻 5. 核心代码骨架参考

### 5.1 State 定义与 Graph 构建
```python
from typing import Annotated, TypedDict, Sequence
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.prebuilt import ToolNode
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
import operator

# 1. 定义 State
class InterviewState(TypedDict):
    # 消息列表，使用 operator.add 实现追加
    messages: Annotated[Sequence[BaseMessage], operator.add]
    interview_plan: list      # 面试问题计划
    current_stage: str        # 当前阶段
    weak_points: list         # 长期记忆：薄弱知识点

# 2. 初始化 Checkpointer (短期记忆)
# 实际使用时建议用绝对路径或配置环境变量
memory = SqliteSaver.from_conn_string("./interview_memory.db")

# 3. 构建 Graph
workflow = StateGraph(InterviewState)

# 添加节点 (伪代码，需替换为实际函数)
workflow.add_node("init", interview_init_node)
workflow.add_node("ask", ask_question_node)
workflow.add_node("evaluate", evaluate_answer_node)
workflow.add_node("tools", ToolNode(tools=[execute_code, search_web]))

# 设置入口和边
workflow.set_entry_point("init")
workflow.add_edge("init", "ask")

# 关键：在 ask 之后中断，等待用户输入
workflow.add_edge("ask", "evaluate")

# 条件边：评估后决定下一步
workflow.add_conditional_edges(
    "evaluate",
    route_after_evaluation, # 自定义路由函数
    {
        "ask_again": "ask",
        "use_tool": "tools",
        "finish": "final_review"
    }
)

workflow.add_edge("tools", "evaluate") # 工具执行完回到评估
workflow.add_edge("final_review", END)

# 4. 编译 (加入中断和记忆)
app = workflow.compile(
    checkpointer=memory,
    interrupt_before=["ask"] # 在提问前中断，等待用户输入上一轮的回答
)
```

### 5.2 处理 Human-in-the-loop (CLI 交互逻辑)
```python
import uuid

# 生成唯一的 thread_id 用于隔离不同用户的对话
thread_id = str(uuid.uuid4())
config = {"configurable": {"thread_id": thread_id}}

# 初始启动
initial_state = {"messages": [HumanMessage(content="你好，我准备好了，请根据我上传的JD开始面试。")]}
app.invoke(initial_state, config)

# 循环交互
while True:
    # 获取当前状态，查看 Agent 停在了哪里
    snapshot = app.get_state(config)
    
    # 如果图已经执行到 END，退出循环
    if snapshot.next == ():
        print("面试结束！")
        break
        
    # 获取用户输入
    user_input = input("\n候选人回答 (输入 'quit' 退出): ")
    if user_input.lower() == 'quit':
        break
        
    # 注入用户输入并恢复执行
    # 注意：LangGraph 0.2+ 推荐使用 Command 恢复
    from langgraph.types import Command
    app.invoke(Command(resume=HumanMessage(content=user_input)), config)
```

---

## 🚨 6. 避坑指南 (必读)

1.  **State 膨胀问题**：不要把 LLM 的中间思考过程（如 JSON 解析前的原始字符串）塞进 State。State 只保留跨节点必须共享的核心数据（如 `messages`, `weak_points`）。
2.  **结构化输出失败**：在 `evaluate` 节点让 LLM 输出评估结果时，**务必**使用 `llm.with_structured_output(EvaluationSchema)`。不要试图用正则去解析 LLM 返回的 Markdown 代码块里的 JSON，一定会出错。
3.  **工具死循环**：如果工具返回的结果不符合预期，Agent 可能会疯狂重复调用同一个工具。**解决办法**：在 Prompt 中明确限制“最多调用 2 次工具”，或在 LangGraph 中设置 `recursion_limit`。
4.  **Token 消耗过快**：多轮面试会导致上下文极长。建议在 `evaluate` 节点中，定期使用一个小模型对历史 `messages` 进行 Summary（摘要），替换掉早期的详细对话。

---

## 🌟 7. 简历包装建议 (项目完成后)

当你在简历上写这个项目时，**不要只写“使用了 LangGraph”**，请参考以下话术：

*   **架构设计**：“基于 LangGraph 设计了包含 5 个核心节点的状态机，利用 `interrupt` 机制实现了 Human-in-the-loop 的多轮面试交互，解决了传统 Chain 无法动态调整流程的痛点。”
*   **RAG 结合**：“摒弃了静态 RAG，设计了动态检索策略。在深挖环节（Depth_Probe），根据候选人回答实时生成 Query 检索向量库，实现了‘千人千面’的压力面试。”
*   **记忆系统**：“设计了双轨记忆系统。短期记忆基于 SqliteSaver 维持上下文，长期记忆通过自定义 State 动态记录候选人薄弱知识点，并在最终复盘节点（Final_Review）进行针对性反馈。”
*   **工具编排**：“集成了代码执行与联网搜索工具，通过 LangGraph 的条件边（Conditional Edges）实现了基于回答质量的动态工具路由，提升了面试评估的客观性。”

---

**👨‍💻 最后的行动指令：**
不要犹豫，今天先完成 **Phase 1 的 Task 1.1 到 1.3**。只要让终端里打印出第一句面试官的开场白，你就已经成功了一半。祝你开发顺利！

## 目录

为你设计了一套符合**企业级 Python AI 项目规范**的目录结构。

这套结构的核心设计思想是：**高内聚低耦合、Prompt 与代码分离、核心逻辑与 UI 分离**。这不仅能让你在开发时思路清晰，更是未来写进简历、展示你具备“工程化落地能力”的重要加分项。

你可以直接参考以下目录结构在本地创建文件夹：

### 📂 MockInterview Pro 项目目录结构

```text
MockInterview-Pro/
│
├── .env                        # 🔒 环境变量配置 (API Keys, 数据库路径等，绝不提交到 Git)
├── .gitignore                  # 🚫 Git 忽略文件配置 (忽略 .env, vector_db/, __pycache__ 等)
├── requirements.txt            # 📦 项目依赖清单 (langchain, langgraph, streamlit 等)
├── README.md                   # 📖 项目说明文档 (包含架构图、运行指南)
├── main.py                     # 🚀 CLI 主入口 (用于终端命令行交互调试)
│
├── data/                       # 📁 原始数据目录 (RAG 知识源)
│   ├── jds/                    # 存放岗位描述 (JD) 的 PDF/TXT 文件
│   └── interviews/             # 存放面经、技术文档的 PDF/TXT 文件
│
├── vector_db/                  # 🗄️ 向量数据库本地持久化目录 (ChromaDB 生成，需加入 .gitignore)
│
├── app/                        # 💻 核心业务代码目录 (Core Logic)
│   ├── __init__.py
│   ├── config.py               # ⚙️ 全局配置 (加载 .env，初始化 LLM、Embeddings 模型实例)
│   ├── state.py                # 🧠 LangGraph 状态定义 (InterviewState TypedDict)
│   │
│   ├── prompts/                # 📝 Prompt 模板目录 (实现 Prompt 与代码分离，方便迭代)
│   │   ├── __init__.py
│   │   ├── init_prompt.py      # 初始化/开场白 Prompt
│   │   ├── evaluate_prompt.py  # 评估回答质量的 Prompt (含结构化输出 Schema)
│   │   └── review_prompt.py    # 最终复盘报告的 Prompt
│   │
│   ├── nodes/                  # 🧩 LangGraph 节点逻辑目录 (避免 graph.py 变成几千行的上帝文件)
│   │   ├── __init__.py
│   │   ├── init_node.py        # 解析 JD，生成面试计划
│   │   ├── evaluate_node.py    # 评估回答，决定路由 (追问/换题/调工具/结束)
│   │   ├── probe_node.py       # 深度追问节点 (结合 RAG)
│   │   └── review_node.py      # 生成最终复盘报告
│   │
│   ├── tools/                  # 🛠️ 自定义工具目录 (Tool Calling)
│   │   ├── __init__.py
│   │   ├── code_executor.py    # Python 代码执行工具 (封装 REPL)
│   │   └── web_search.py       # 联网搜索工具 (封装 Tavily API)
│   │
│   ├── rag/                    # 📚 RAG 知识库管理目录
│   │   ├── __init__.py
│   │   ├── ingest.py           # 文档加载、切分、向量化入库逻辑
│   │   └── retriever.py        # 检索器封装 (根据 Query 动态检索)
│   │
│   ├── memory/                 # 💾 记忆管理目录
│   │   ├── __init__.py
│   │   └── long_term.py        # 长期记忆管理 (读写 SQLite/JSON，管理 weak_points)
│   │
│   ├── graph.py                # 🕸️ LangGraph 核心编排 (定义节点、边、条件路由、编译 Graph)
│   │
│   └── ui/                     # 🎨 前端 UI 目录
│       ├── __init__.py
│       ├── streamlit_app.py    # Streamlit 主程序 (聊天界面、文件上传)
│       └── components.py       # 自定义 UI 组件 (如：折叠面板展示 Agent 思考过程)
│
└── tests/                      # 🧪 单元测试目录 (可选，但推荐)
    ├── test_tools.py           # 测试代码执行和搜索工具是否正常
    └── test_rag.py             # 测试 RAG 检索结果是否准确
```

---

### 💡 核心目录设计说明（为什么这么分？）

#### 1. 为什么要把 `prompts/` 单独拎出来？
*   **痛点**：新手常把几百字的 Prompt 直接写在 Python 代码的字符串里，导致代码又长又乱，且修改 Prompt 需要重启服务。
*   **优势**：单独抽出后，你可以使用 LangChain 的 `PromptTemplate` 或 `ChatPromptTemplate` 进行变量注入。未来如果要优化 Prompt，只需修改 `prompts/` 下的文件，无需改动核心业务逻辑。

#### 2. 为什么要把 `nodes/` 和 `graph.py` 分离？
*   **痛点**：如果把所有的节点函数（初始化、评估、追问、复盘）都写在 `graph.py` 里，这个文件会迅速膨胀到上千行，极难维护。
*   **优势**：`nodes/` 目录只负责**具体的业务逻辑处理**（如调用 LLM、解析 JSON、更新 State）；而 `graph.py` 只负责**编排**（定义节点顺序、条件边、编译）。这让架构一目了然。

#### 3. 为什么要有独立的 `config.py`？
*   **优势**：集中管理所有的 API Key、模型名称（如 `gpt-4o-mini`）、向量库路径。其他文件只需 `from app.config import llm, embeddings` 即可，避免到处硬编码。

---

### 🚀 运行与调试指南

按照这个目录结构，你的日常开发流程将非常顺畅：

**1. 环境初始化**
```bash
# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 配置环境变量 (在 .env 中填入你的 Key)
echo "OPENAI_API_KEY=sk-xxx" > .env
echo "TAVILY_API_KEY=tvly-xxx" >> .env
```

**2. 数据处理 (RAG 准备)**
```bash
# 将你的 JD 和面经放入 data/jds/ 和 data/interviews/
# 运行 ingest 脚本构建向量库
python -c "from app.rag.ingest import build_vectorstore; build_vectorstore()"
```

**3. CLI 模式调试 (Phase 1-4 推荐)**
```bash
# 在终端进行纯文本交互，方便看 Log 和 Debug
python main.py 
```

**4. UI 模式展示 (Phase 5 推荐)**
```bash
# 启动 Streamlit Web 界面
streamlit run app/ui/streamlit_app.py
```

---

### ⚠️ 新手极易踩坑的 `.gitignore` 配置

既然你要做项目管理和后续展示，**千万不要把敏感信息和冗余文件传到 GitHub**。请确保你的 `.gitignore` 包含以下内容：

```text
# 环境变量 (绝对机密)
.env

# 向量数据库本地文件 (体积大且因机器而异)
vector_db/
chroma.sqlite3

# Python 缓存
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
venv/
env/

# IDE 配置
.idea/
.vscode/
*.swp

# 系统文件
.DS_Store
Thumbs.db
```

---

**👨‍💻 下一步行动建议：**
你现在可以打开终端，使用 `mkdir` 命令把上述目录结构建出来，并创建好空的 `__init__.py` 和 `.env` 文件。
**看着这个整齐的目录结构，你的“架构师”思维就已经建立起来了。** 接下来，就是往 `app/config.py` 和 `app/state.py` 里填充第一行代码了。加油！