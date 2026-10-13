# StarVision 后端

本目录实现 FastAPI 控制面和独立单 GPU Worker。API 进程不加载 CUDA 模型；真实模块仅由 Worker 延迟加载。前端只通过 REST/SSE 访问系统，预构建的 `frontend/dist/` 由 FastAPI 同源提供。

## 离线启动

从项目根目录执行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/launch-starvision-real.ps1 -ValidateOnly
```

一键启动只需要已安装 `requirements.txt` 的 Python 环境、完整本地权重和 `frontend/dist/index.html`，不会调用 npm、Git 或网络下载。

Linux 可分别启动：

```bash
export STARVISION_BACKEND_DATA_ROOT=backend/runtime-data
export STARVISION_BACKEND_ALLOWED_ORIGINS=http://127.0.0.1:8000
export STARVISION_CODE_IDENTITY=release-package
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
python -m backend.worker.main --mode real --config configs/default.yaml
```

页面为 `http://127.0.0.1:8000/`，Swagger UI 为 `http://127.0.0.1:8000/docs`，存活与就绪接口分别是 `/api/v1/health/live` 和 `/api/v1/health/ready`。API 与 Worker 必须共享 `STARVISION_BACKEND_DATA_ROOT`。

## 运行边界

- Fake Worker 仅用于无 GPU 接口联调，不能作为模型精度、性能或生产验收证据。
- `ready=200` 只表示数据库、存储、Worker 心跳、模块注册和部署文件满足运行条件，不等于八模块已完成本次全量测评。
- 定位、计数、分割等结果图由 Worker 生成 Artifact；浏览器不重绘模型证据。
- 固定接口快照位于 `backend/openapi-v1.json`。

## 测试

```bash
python -m pytest backend/tests -q --import-mode=importlib
```
