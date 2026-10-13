# 前端业务工具目录

本目录包含不依赖页面 DOM 的 API 客户端、模块合同和状态/展示映射。每个工具文件都有同名测试文件。

| 文件 | 作用 |
| --- | --- |
| `api.ts` | v1 REST/SSE 客户端、DTO、Cookie 会话、错误信封与受控请求头。 |
| `api.test.ts` | 验证会话、任务、上传、模块执行、SSE 分帧与错误处理。 |
| `module-contract.ts` | 八模块公开 Web 表单字段、参数校验、单/双时相证据角色映射；不暴露已退役 Web 参数。 |
| `module-contract.test.ts` | 验证字段类型、默认值、范围、枚举和必填参数。 |
| `home-task.ts` | 首页快捷任务定义、八模块入口数据和变化任务本地路由提示。 |
| `home-task.test.ts` | 验证快捷任务与模块提示映射。 |
| `task-state.ts` | 任务快照与 SSE 事件的状态折叠、终态识别和状态文案。 |
| `task-state.test.ts` | 验证事件去重、状态迁移和终态规则。 |
| `result-presentation.ts` | 将后端标准 `ModuleResult` 映射为文字、指标与可信 artifact `download_url`；定位、计数和语义分割使用后端结果图，变化检测保留独立掩膜/标注。 |
| `result-presentation.test.ts` | 验证八模块输出映射、后端 Overlay Artifact、变化检测掩膜和结构化统计。 |
| `controlled-api-image-url.ts` | 将 Asset/Artifact 图片限制在配置的 API Origin 与受控下载路径，并安全解析跨 Origin 相对 URL。 |
| `controlled-api-image-url.test.ts` | 验证跨 Origin 解析、同源相对 URL、受控端点类型和恶意 URL 拒绝。 |
| `layout.ts` | 根据浏览器宽度计算三栏工作台布局模式和列宽。 |
| `layout.test.ts` | 验证宽屏、紧凑和堆叠布局阈值。 |
| `viewport.ts` | 计算画板缩放与视口变换，避免浏览器缩放导致界面拉伸。 |
| `viewport.test.ts` | 验证缩放比例和宽高比保持规则。 |
| `use-protected-image-source.ts` | Header 调试会话下用带认证的 `fetch` 读取受保护图片并管理 Blob URL；Cookie 模式直接使用受控 URL。 |
| `use-protected-image-source.test.tsx` | 验证开发 Header、Cookie 模式、Origin/路径拒绝、来源切换、Blob URL 生命周期和请求失败状态。 |

这里的接口类型必须以 `backend/openapi-v1.json` 和后端 v1 Schema 为准；不要在页面组件中复制请求或参数校验逻辑。
