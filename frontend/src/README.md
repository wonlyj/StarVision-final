# 应用源码目录

本目录是 React + TypeScript 的业务源码。组件负责视图与交互，`lib/` 负责 API 契约、状态和纯映射逻辑。

| 文件/目录 | 作用 |
| --- | --- |
| `main.tsx` | React 挂载入口，创建根节点并加载 `App`。 |
| `App.tsx` | 会话初始化、影像上传、任务提交、SSE 状态同步、资源舱和历史任务编排。 |
| `App.test.tsx` | 验证根应用的 API 编排、并发隔离、任务状态和资源舱数据流。 |
| `App.css` | 全局颜色、三栏布局、响应式规则、滚动、结果和灯箱样式。 |
| `assets.ts` | 用户提供静态素材的唯一 URL 注册表。 |
| `assets.test.ts` | 验证素材注册表只保留实际需要的资源。 |
| `vite-env.d.ts` | Vite 客户端类型声明。 |
| `components/` | 可复用页面组件；详见 [components/README.md](./components/README.md)。 |
| `lib/` | API、模块合同与纯业务工具；详见 [lib/README.md](./lib/README.md)。 |

不要在组件中直接写服务器本机路径、Base64 图像或未注册静态文件 URL。资产使用后端
`preview_url`，结果图使用 `artifacts[].download_url`。视觉定位、目标计数和语义分割不得在
浏览器中根据坐标或掩膜数据重新绘制；变化检测保留独立的掩膜对照逻辑。
