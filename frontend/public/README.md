# 静态资源目录

Vite 会将本目录内容原样发布到站点根路径。例如
`public/local-assets/logo.png` 在页面中应通过 `/local-assets/logo.png` 访问，而不是通过相对文件路径访问。

| 路径 | 作用 |
| --- | --- |
| `local-assets/` | 用户提供并由前端实际消费的独立 PNG 视觉素材；文件用途见 [local-assets/README.md](./local-assets/README.md)。 |

新增静态素材前，先确认其具备独立源文件、在 `src/assets.ts` 中有明确注册，并至少被一个界面组件使用。
未注册或未引用的素材不应长期保留在本目录。
