# StarVision 前端

本目录保留 React + TypeScript 完整源码，并随项目包提供生产构建 `dist/`。FastAPI 在同一地址提供 SPA 与 `/api/v1/*`，因此正式离线运行不需要 Node.js、npm、`node_modules/` 或互联网。

## 功能

- 八个遥感任务的显式入口与自然语言自动路由；
- 受控影像上传、任务快照、SSE 事件续连、取消与恢复；
- 直接显示后端提供的变化掩膜、定位框、计数框和分割叠加图 Artifact；
- 只消费版本化 REST/SSE 接口，不直接调用模型或在线大模型 API。

## 离线运行

根目录一键启动脚本只检查 `frontend/dist/index.html`，随后启动 FastAPI 与 Real Worker：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/launch-starvision-real.ps1 -ValidateOnly
```

运行页面：`http://127.0.0.1:8000/`；API 文档：`http://127.0.0.1:8000/docs`。

## 修改源码后重新构建

以下步骤只在开发机修改前端时执行，不属于项目运行流程：

```bash
cd frontend
npm ci
npm test -- --run
npm run build
```

构建后保留新的 `dist/`，删除 `node_modules/` 和 `.env.local`。默认生产构建使用同源 `/api`，无需写入机器地址。

## 目录

```text
frontend/
├── dist/                   # 提交并离线提供的生产构建
├── public/                 # 原样发布的静态资源
├── src/                    # React、组件、REST/SSE 与类型定义
├── index.html              # Vite 源入口
├── package.json
├── package-lock.json
├── vite.config.ts
├── tsconfig.json
├── tsconfig.node.json
└── README.md
```

`node_modules/` 是可重建的开发依赖，体积大且带平台相关文件，不纳入项目包。`package-lock.json` 用于锁定以后重建源码时的依赖版本。
