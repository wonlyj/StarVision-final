# StarVision 独立客观分评测 API

此服务直接使用 StarVision 的本地共享 Qwen2-VL 基座、视觉问答 LoRA、变化描述 LoRA 和定位头。无需启动 React 页面、`backend.api`、SQLite 任务系统或原有 Worker，也不依赖 `participant_api_starter-main` 目录。

完整部署步骤见 [Linux 4090 部署与客观分评测指南](../docs/competition-api-deployment.md)。

## 调用链与推理范围

```text
测评网站 -> 公网 HTTPS/Caddy 或隧道 -> FastAPI :9001
                                         -> 单个推理线程
                                         -> 本地图片 + 共享基座/任务权重
                                         -> 协议 2.0 答案
```

- `/healthz` 和 `/v1/predict` 都使用 `Authorization: Bearer <MODEL_API_KEY>`。
- 启动先校验清单和所有图片哈希，加载基座、两个 Adapter 和定位头，分别预热单图、双图和定位；成功后才提供 `ready`。这是加载与合成推理检查，不是准确率验收。
- `dataset_id` 从清单读取；正式包更换时修改 `--package`，不修改程序。
- 单图文本/枚举/选择/整数：使用视觉问答 LoRA，题干中包含完整作答约束和选项。
- 双图文本/区域枚举：使用变化描述 LoRA，图片顺序保持变化前、变化后。
- 普通枚举/选择通过 token 前缀约束生成请求给定的原标签。标准双图变化区域题先用同一个变化描述 LoRA 生成自然描述，只把唯一、明确的整图方位转换为请求允许的标签；缺少明确方位时，由同一个 LoRA 补充一次带位置要求的描述，仍不明确才回退到原提示与原标签约束解码。相对参照物的方位不能直接当成整图标签。不支持的区域标签保持原流程。
- 每题仍只使用原来的一个任务模块，不调用变化检测、图像描述或其他专家做融合。变化区域题生成一至三次，始终使用同一适配器；不增加基座或权重。此前单字母映射和扩展区域提示使开发变化得分从 1.6 降至 0.4，已撤销；第四轮完整开发测评的变化得分为 5.6。新候选仍须通过官方成绩验证。
- 定位：API 去除可识别的操作/坐标格式说明，识别长坐标说明后的 `Description:` 目标段，保留目标及邻域描述。使用现有归一化器和保守中文语法规则处理已知表达，无法完整转换的表达保留。常规日志仅记录 token 数、未知词数、是否截断；题目只在主动启用私人诊断时记录，不记录密钥。
- 定位输出使用现有定位头的归一化 `xyxy`，校验原图尺寸后乘宽高转为原图像素框；不生成可视化叠图。
- 上一部署版本 full100 总分 18.4，变化理解 6.0，定位 0.4；定位判对最长灰船。当前稳定性候选增加上下文/低置信恢复的网格裁剪交叉核验，保持原置信度门槛，最多 10 次同一定位头。弱置信度增益的细化须保持几何一致；已确认恢复目标的最后细化不能无依据变成小子集。车辆、草坪在 Windows 与捕获 Linux 粗框对照中输出一致，灰船 Windows 框保持上一版；对照尚非 Linux 新部署，也不是新官方成绩。图页见 [稳定性候选](validation/grounding-review-stability-20261011/index.html)，操作与回退见 [STABILITY-UPDATE.md](STABILITY-UPDATE.md)。
- 整数题当前走视觉问答的数量理解；不自动调用计数模块。变化区域题当前走双图语言推理，不把变化检测 mask 强行映射成未知区域标签。这是可运行的适配基线，得分必须由主办方开发集验证；不能宣称八模块均参加本次每题推理。
- 不根据 `item_id`、图片编号或开发集答案路由/查表；不使用金标。

每个进程一个共享基座，只允许一个预测在执行，第二个预测立即返回 `503 model_busy`。健康检查保持异步可响应。默认推理请求限时 110 秒，为网站的 120 秒上限预留网络时间。HTTP 超时不会停止已提交的 CUDA 工作或释放推理锁；超时、CUDA RuntimeError 后健康检查为 503，需重启进程恢复。如果 CUDA 长时间卡住，停止进程可能要由服务管理器在宽限期后终止。普通无效答案返回 502，不捏造结果。

只运行一个服务实例，不与原有真实 Worker 争用同一 GPU；不要开启 Uvicorn 多 Worker、自动重载或开发调试模式。

## 命令

从项目根目录，使用安装好依赖的 Python：

```bash
python -m competition_api verify --package /path/to/dev100-images
python -m competition_api serve --package /path/to/dev100-images
python -m competition_api check --origin http://127.0.0.1:9001 --package /path/to/dev100-images
python -m competition_api check --origin https://your-domain.example --package /path/to/dev100-images --all-types
```

`serve` 和 `check` 从各自进程的环境变量读取同一个 `MODEL_API_KEY`。`verify` 无需密钥、模型或 GPU。

`check` 发合成问题，不提交网站、不消耗主办方次数，也不产生官方成绩。`--all-types` 增加枚举、选择、整数、定位、双图变化区域及中文定位检查；正常双图包共 8 次预测。其任一失败即应先修复，再提交网站 smoke。

## 验证

```bash
python -m pytest competition_api/tests -q --import-mode=importlib
python -m scripts.validate_competition_api --package /path/to/dev100-images --output /path/to/new-real-smoke.json
```

第一条验证协议、错误分支与并发，并在 CPU 上使用现有定位词表验证输入兼容性；不验证准确率。第二条加载真实权重，在图片包上发合成问题，记录接口状态、耗时、显存及基座加载次数；不记录题干、答案或密钥。输出文件必须是新路径，保留此前检查证据。

当前候选按 [STABILITY-UPDATE.md](STABILITY-UPDATE.md) 更新、比较和回退。代码测试、真实权重 HTTP 回放及非定位答案回归证据见 `validation/stability-20261011/package-verification.json`；这些检查不等于定位准确率验收。历史交付包及指南均保留，私人证据不进入部署包。

开发诊断通过 `validation/diagnostics.enabled` 文件启用，默认不记录题目。启用后在本机 `validation/private-inference-traces.jsonl` 保存题干、选项、图片标识、预测、定位整图/局部输入与选择，以及变化区域题的原描述、补充描述、转换标签和是否回退，文件权限为 600，最多 256 条/8 MB。不读取或记录鉴权头、API Key、Cookie；不发送到外部服务。仅在开发 smoke 或 full 诊断期间主动开启，完成后移除开关；不得把私人诊断文件加入发布压缩包。仅成功完成模型作答的请求会写入；这些预测不是标准答案。

旧回退包的诊断上限是 64 条/2 MB，不能直接用于完整 100 题采集。仅扩容的历史交付见 [DEV100-DIAGNOSTICS.md](DEV100-DIAGNOSTICS.md)；本次无需再单独部署该包，直接按 [TARGETED-UPDATE.md](TARGETED-UPDATE.md) 更新、先 smoke 再 full，并核对 100 个唯一题号。

新增文件的传输校验见本目录 `SHA256SUMS.txt`。根目录原发布清单用于原发布文件；本轮新增文件由此附加清单覆盖。验证报告不纳入代码清单。
