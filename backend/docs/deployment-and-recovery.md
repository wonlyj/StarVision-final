# StarVision 后端部署与恢复手册

## 进程与目录

完整部署包含静态 React 前端、无 CUDA 的 API 与唯一持有 CUDA 的 Worker。只有后两者是 Python
常驻进程，并共享同一 SQLite 数据库和受控存储根目录。生产环境应把 `frontend/` 构建产物交由
静态服务器或反向代理提供，不运行 Vite 开发服务器。反向代理负责 TLS、请求体上限和 SSE 透传，
必须关闭 SSE 响应缓冲。

运行目录至少包含：

```text
runtime-data/
├─ db/starvision.sqlite3
└─ storage/
   ├─ assets/
   ├─ previews/
   ├─ artifacts/
   └─ tmp/
```

该目录不得置于 Git 中。生产环境应由独立系统账户写入，并由操作系统限制其他账户读取。

## 启动顺序

1. 确认代码 commit、配置文件与八模块部署文件属于同一次受控发布。
2. 设置相同的 `STARVISION_BACKEND_DATA_ROOT`、`STARVISION_CODE_IDENTITY` 和允许的前端 Origin。
3. 启动 API，验证 `live=200` 且 Worker 未启动时 `ready=503`。
4. 启动 `--mode real` Worker。Worker 会先检查八模块注册和主要部署文件，不通过时直接退出。
5. 等待新心跳，确认 `ready=200`、`runtime.worker.runtime_mode=real`、`verification.artifact_paths_verified=true`。
6. 构建并部署前端静态文件；设置精确允许的 API Origin/Host，HTTPS 下启用 Secure Cookie。
7. 使用受控样例完成浏览器到八模块真实 Worker 的 smoke；不要仅凭就绪检查宣称模型生产可用。

Fake Worker 只能用于 CI 和前端联调。它始终保持生产就绪为 503。

## 优雅停止与升级

先停止 Worker 领取新任务，再等待当前模块安全边界完成；随后停止 API。升级时使用“停止 Worker → 备份数据库 → 切换同版本 API/迁移 → 启动同版本 Worker”的顺序。禁止同时运行两个真实 GPU Worker。

SQLite 迁移由 API/Worker 初始化时前向执行。迁移前复制数据库文件及 `-wal`、`-shm` 文件，或在所有进程停止后复制主数据库。不要在 Worker 活跃时直接替换数据库。

## 崩溃恢复

- Worker 崩溃后，任务 lease 到期会进入 `interrupted`，并保留 Attempt 与事件证据。
- 客户端必须通过 `POST /api/v1/tasks/{task_id}/retry` 创建新任务；不得把旧任务原地改回 queued。
- `mode=full` 重跑整个任务；`mode=failed_steps` 只复用上一任务中已持久化的成功步骤，并重跑失败及其依赖步骤。
- API 重启不修改任务状态。SSE 客户端携带 `Last-Event-ID` 恢复事件，并在事件历史不可用时回退到任务快照。
- 若 CUDA 上下文异常，停止 Worker 进程后再重启，避免在损坏的进程内继续领取任务。

## 故障判定

| 现象 | 判定与处理 |
| --- | --- |
| `live=503` 或无法连接 | API 进程/反向代理故障；不改任务记录 |
| `live=200, ready=503` | 检查数据库、存储、Worker 心跳、注册和部署文件状态 |
| `QUEUE_FULL` | 等待队列下降；检查 Worker 是否离线或任务是否长期运行 |
| `WORKER_LEASE_EXPIRED` | 保留旧任务证据，创建显式重试 |
| `WEIGHTS_MISSING` | 修复受控部署路径，不要切到未知替代权重 |
| `ASSET_IN_USE` | 等待引用任务终态后再删除资产 |

## 备份与清理

任务、事件、Attempt 和产物元数据是验收证据。清理前先定义保留期，并保证数据库记录与物理文件一致。系统对 Conversation/Asset 采用软删除；物理清理应作为低优先级维护作业，在确认无非终态任务引用后执行。

## 发布验收

- API 全量测试、Orchestrator 全量测试与仓库全量测试通过。
- 前端锁定依赖安装、Vitest 与生产构建通过；浏览器不绕过 REST/SSE 调用模型。
- OpenAPI 快照无漂移。
- 无 Worker 与 Fake Worker 时 `ready=503`；真实 Worker 注册和部署检查通过后才可为 200。
- 八模块逐项真实 smoke、默认路径验收、延迟和峰值显存结果可追溯到 `STARVISION_CODE_IDENTITY`。
- 生产 Origin、Host、TLS、Secure Cookie、SSE 透传与 Artifact 认证读取经过浏览器验证。
- 日志、HTTP JSON、SSE 与任务结果中不包含服务器路径、环境变量、Base64 大对象或堆栈。
