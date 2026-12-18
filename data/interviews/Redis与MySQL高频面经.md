# Redis 与 MySQL 高频面经与深挖考点

## 1. Redis 持久化与高可用
- **RDB vs AOF**：
  - RDB 通过 `fork()` 子进程利用写时复制（Copy-On-Write）生成二进制快照，恢复快但可能丢失最后一次快照后的数据；大内存实例 `fork` 时页表拷贝可能引发短时阻塞。
  - AOF 记录写命令日志，支持 `always` / `everysec` / `no` 三种刷盘策略；Redis 4.0+ 推荐混合持久化（RDB 头 + 增量 AOF）。
- **缓存三大问题与治理**：
  - **缓存穿透**：布隆过滤器 + 缓存空对象（短 TTL）。
  - **缓存击穿**：热点 Key 永不过期（逻辑过期异步重建）或分布式互斥锁（Singleflight）。
  - **缓存雪崩**：随机打散 TTL + 多级缓存 + 熔断降级。
- **集群模式**：主从复制（全量/增量 `repl_backlog_buffer`）、Sentinel 哨兵、Redis Cluster（16384 个哈希槽与 Gossip 协议）。

## 2. MySQL InnoDB 索引与事务
- **B+ 树索引**：非叶子节点只存键值与指针，扇出更高、树高更矮（3 层可存千万级数据）；叶子节点双向链表便于范围查询。聚簇索引存完整行数据，二级索引存主键值（回表问题，可用覆盖索引优化）。
- **MVCC 与隔离级别**：
  - 通过隐藏列 `trx_id`、`roll_pointer`、Undo Log 版本链和 ReadView 实现快照读（RC 每次查询生成新 ReadView，RR 事务首次查询复用 ReadView）。
  - 幻读如何解决？RR 级别下快照读靠 MVCC，当前读（`SELECT ... FOR UPDATE`）靠 Next-Key Lock（Record Lock + Gap Lock）。
- **慢 SQL 排查**：`EXPLAIN` 关注 `type`（避免 ALL）、`key`、`rows`、`Extra`（避免 Using filesort / Using temporary），遵循最左前缀原则。
