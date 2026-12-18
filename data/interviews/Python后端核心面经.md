# Python 后端核心面经与深挖考点

## 1. GIL（全局解释器锁）与并发模型
- **核心原理**：CPython 解释器中同一时刻只允许一个线程执行 Python 字节码，主要为了保护引用计数内存管理的线程安全。
- **深挖追问方向**：
  - CPU 密集型任务如何绕过 GIL？（`multiprocessing` 多进程、C/Rust 扩展如 NumPy 释放 GIL、Python 3.13+ Free-Threaded 实验特性）。
  - IO 密集型任务为什么多线程或 `asyncio` 依然有效？（网络/磁盘 IO 系统调用期间会主动释放 GIL）。
  - `asyncio` 事件循环的底层多路复用机制是什么？（Linux `epoll`、macOS `kqueue`、Windows `IOCP`）。

## 2. Python 内存管理与垃圾回收
- **核心机制**：引用计数为主，标记-清除（解决循环引用）+ 分代回收（0/1/2 代）为辅；小对象（<=512B）采用 pymalloc 内存池（Arena/Pool/Block）。
- **深挖追问方向**：
  - 线上服务出现内存泄漏如何排查？（`tracemalloc`、`objgraph`、`gc.garbage`、循环引用中重写 `__del__` 的历史问题）。
  - 为什么大列表清空后 RSS 内存没有立刻归还操作系统？（glibc malloc / pymalloc 内存池缓存机制）。

## 3. FastAPI / Web 后端工程实践
- **异步陷阱**：在 `async def` 路由中直接调用同步阻塞库（如 `requests`、同步 ORM）会卡死整个事件循环；应改用 `httpx` / `asyncpg` 或放到 `def` 路由由线程池执行。
- **高并发治理**：限流（令牌桶/滑动窗口）、超时与熔断、连接池配置（PostgreSQL/Redis）、结构化日志与链路追踪（OpenTelemetry）。
