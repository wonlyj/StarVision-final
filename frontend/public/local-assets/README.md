# StarVision 视觉素材

本目录保存本地 PNG 与 SVG 素材。运行时 URL 由 `src/assets.ts` 统一注册为
`/local-assets/<filename>`；组件只使用注册表，不直接拼接素材文件名。

| 文件 | 界面用途 |
| --- | --- |
| `logo.png` | StarVision 品牌标识。 |
| `resource.png` | 顶栏“资源舱”图标。 |
| `new-task.png` | 新建任务入口图标。 |
| `shortcut-change-detection.svg` | 变化检测快捷入口图标。 |
| `shortcut-change-captioning.svg` | 变化描述快捷入口图标。 |
| `shortcut-image-captioning.svg` | 影像描述快捷入口图标。 |
| `shortcut-visual-qa.svg` | 视觉问答快捷入口图标。 |
| `shortcut-visual-grounding.svg` | 视觉定位快捷入口图标。 |
| `shortcut-object-counting.svg` | 目标计数快捷入口图标。 |
| `shortcut-scene-classification.svg` | 场景分类快捷入口图标。 |
| `shortcut-semantic-segmentation.svg` | 语义分割快捷入口图标。 |
| `hero-satellite.png` | 中间任务区域的卫星与地球横幅背景。 |
| `topography.png` | 首页地形纹理视觉元素。 |
| `target.png` | 首页目标定位视觉元素。 |
| `card-change.png` | 变化分析任务卡图标。 |
| `card-vqa.png` | 视觉问答任务卡图标。 |
| `card-count.png` | 目标计数任务卡图标。 |
| `composer-upload.png` | 输入框上传影像操作图标。 |
| `composer-model.png` | 输入框模型选择操作图标。 |
| `composer-send.png` | 输入框发送任务操作图标。 |
| `right-background.png` | 右侧影像与证据栏目背景。 |
| `evidence-card-background.png` | 右侧证据卡背景插图。 |
| `upload-icon.png` | 右侧影像空状态图标。 |
| `info.png` | 任务提示信息图标。 |
| `status-dot.png` | 服务或任务状态圆点。 |
| `workspace.png` | 团队工作区入口图标。 |

PNG 素材来自项目本地设计资源；快捷入口 SVG 使用 [Lucide](https://lucide.dev) 的开源图标（ISC 许可证）。替换时应使用同类独立素材文件，不能用截图裁切替代。
