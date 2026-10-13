# 页面组件目录

每个组件均使用同名 `*.test.tsx` 文件验证可见行为和无障碍约束。

| 文件 | 作用 |
| --- | --- |
| `DashboardChrome.tsx` | 固定顶栏与左侧栏：品牌、资源舱入口、八模块快捷入口、最近任务和工作区入口。 |
| `DashboardChrome.test.tsx` | 验证快捷入口、最近任务展示、资源舱触发、滚动和时间格式。 |
| `HomeArtboard.tsx` | 同页新建任务表单：模块选择、参数、影像槽位、输入框，以及编辑态与任务态容器切换。 |
| `HomeArtboard.test.tsx` | 验证提交校验、模块门控、证据模式、快捷入口和本地预览保留。 |
| `TaskArtboard.tsx` | 中间任务主区域与右侧执行信息：运行、完成、失败、取消、结果和重新分析。 |
| `TaskArtboard.test.tsx` | 验证快照结果、状态文案、重试入口和服务端证据重建。 |
| `EvidencePreview.tsx` | 输入影像、双时相/通用证据、独立变化检测掩膜、后端语义分割结果图及放大入口；Header 调试模式使用认证 Blob URL。 |
| `EvidencePreview.test.tsx` | 验证受控 URL、叠加几何、显示模式、加载门控和预览更新。 |
| `ImageLightbox.tsx` | 可访问的原图/结果图放大对话框，支持 Escape、焦点恢复和错误提示。 |
| `ImageLightbox.test.tsx` | 验证灯箱打开、关闭、键盘焦点和错误状态。 |
| `ResourceBay.tsx` | 资源舱面板：模块运行状态、当前证据和历史任务。 |
| `ResourceBay.test.tsx` | 验证模块状态中文映射、面板标签、历史和重试行为。 |
| `ResultWorkbench.tsx` | 统一渲染八模块标准化结果：文字、指标、Top-K、统计和后端 Artifact 结果图说明。 |
| `ResultWorkbench.test.tsx` | 验证各类标准结果在结果工作台中的展示。 |

组件不直接调用模型；请求与 SSE 统一由 `src/App.tsx` 和 `src/lib/api.ts` 编排。
视觉定位、目标计数和语义分割只展示后端 `download_url` 对应结果图，不在组件中重绘框或分割掩膜；
变化检测的 `change_mask` 展示保持独立。
