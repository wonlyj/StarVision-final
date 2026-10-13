# Linux 4090 部署与客观分评测指南

更新日期：2026-10-08。代码在 Windows 上开发；目标 Linux 的发行版、驱动、SSH 与公网条件仍需现场确认。本指南不表示已在实验室 4090 完成部署。

依据：[主办方接入说明](https://47-85-21-127.sslip.io/help#predict)、选手示例 `PROTOCOL_2_0.md` 与用户提供的初赛 PDF。开发集是 100 题，smoke 是 8 题，125 张图片；开发分仅用于调试。正式集的图片包、dataset_id 和测评时间以主办方通知为准。

## 1. 当前电脑开发与验证

已检查本机 `D:\anaconda3\envs\starvision\python.exe`：Python 3.11.15、PyTorch 2.11.0+cu128、torchvision 0.26.0+cu128，CUDA 可用，实际 GPU 为 RTX 5060。`pip check` 通过。浏览器电脑是否为 5060/5090 不影响远端评测。

在 PowerShell 进入项目根目录：

```powershell
Set-Location -LiteralPath 'D:\StarVision-完整项目'
& 'D:\anaconda3\envs\starvision\python.exe' -m competition_api verify --package 'D:\Datasets\rsu-dev100\dev100-images'
& 'D:\anaconda3\envs\starvision\python.exe' -m pytest competition_api/tests -q --import-mode=importlib
```

需要手动启动本机服务时，从密码管理器输入队伍自行生成的至少 32 字符随机密钥；此输入不进入命令历史：

```powershell
$secureModelKey = Read-Host 'MODEL_API_KEY' -AsSecureString
$env:MODEL_API_KEY = [System.Net.NetworkCredential]::new('', $secureModelKey).Password
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
& 'D:\anaconda3\envs\starvision\python.exe' -m competition_api serve --package 'D:\Datasets\rsu-dev100\dev100-images'
```

另开终端，进入同一项目目录、设置同一个 Key，然后：

```powershell
& 'D:\anaconda3\envs\starvision\python.exe' -m competition_api check --origin 'http://127.0.0.1:9001' --package 'D:\Datasets\rsu-dev100\dev100-images' --all-types
```

停止条件：图片校验、接口测试、真实模型启动或答案类型检查失败时，先处理错误，不登记公网地址或提交主办方测评。

## 2. 复制到 Linux

复制两项：

1. 当前完整项目文件夹（包含本轮新增 `competition_api/`、配置、脚本、指南以及全部原权重）。不要复制 Windows 的 Conda 环境。若打包工具按 `.gitignore` 排除权重，得到的将不是完整项目；传输后务必校验模型。
2. 完整 `dev100-images/`，保持 `manifest.json` 与 `assets/` 同级，不改图片名称和内容。

Linux 可采用下列目录，也可换成该机用户有权限的目录；后续所有命令保持一致：

```text
/srv/StarVision/
  competition_api/
  configs/competition-api.yaml
  models/Qwen2-VL-2B-Instruct/
  modules/.../weights/
/srv/datasets/dev100-images/
  manifest.json
  assets/
```

无需复制下载的示例项目；本实现已独立运行。下面的 `/srv`、用户名与域名是部署模板，执行前替换为实验室真实路径，不是要求占用已有目录。

若该机 SSH 可用，可从 Windows PowerShell 传输到有写权限的父目录（替换账号、地址与目标父目录，避免覆盖已有项目）：

```powershell
scp -r 'D:\StarVision-完整项目' labuser@GPU_HOST:/home/labuser/deploy/
scp -r 'D:\Datasets\rsu-dev100\dev100-images' labuser@GPU_HOST:/home/labuser/datasets/
```

也可使用移动硬盘或实验室既有传输方式。只要代码和权重完整、图片哈希不变，路径可不同。

## 3. 先检查 4090 环境

在 Linux 上执行只读检查：

```bash
cat /etc/os-release
uname -m
nvidia-smi
python3 --version
command -v conda || true
```

确认 GPU 型号、空闲显存、驱动版本、Linux x86_64、是否已有可用 Python 3.11 环境。显卡需能稳定供电散热；评测时不要运行其他占满显存的训练作业。驱动调整由实验室维护者确认，不能直接照搬 Windows 驱动或环境文件。

优先复用经过兼容性检查的专用环境；多人共用环境不整体升级。Windows `.exe` 和 Conda 二进制不能直接在 Linux 使用。无合适环境时，在项目内创建 Linux 环境：

```bash
cd /srv/StarVision
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

若该机只有 Conda，也可由维护者创建 `conda create -n starvision-eval python=3.11` 并激活；此后 systemd 示例的解释器路径须改为该环境真实 `python` 路径。若缺少 Python 3.11/venv，按实际发行版由维护者补齐，不假设所有系统都支持同一 apt 命令。

## 4. 安装 CUDA PyTorch 与推理依赖

本机已运行的参考组合是 torch 2.11.0 / torchvision 0.26.0 / CUDA 12.8。已只读确认官方 cu128 源存在 Python 3.11 Linux x86_64 对应 wheel；这只证明可下载安装，不证明目标驱动已兼容。

若 4090 驱动经维护者确认支持这组 wheel，先查看安装计划，再安装到专用环境：

```bash
python -m pip install --dry-run torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --dry-run -r requirements.txt -c competition_api/constraints-reference.txt
python -m pip install -r requirements.txt -c competition_api/constraints-reference.txt
python -m pip check
```

`constraints-reference.txt` 固定本机已观察到的关键包版本，适用于复现参考；OpenCV 使用 Linux 无桌面版本，不依赖本机 Conda 包的 Windows 构建。沿用项目唯一的根目录 `requirements.txt` 安装 Python 依赖，避免另建一份会漂移的依赖清单。独立 API 不执行训练或全量公开数据集评测，运行它不要求额外安装 Java 文本指标运行时或前端 Node.js。

如果驱动不支持这组 wheel，停止此阶段，根据 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/) 和 [NVIDIA CUDA 兼容性](https://docs.nvidia.com/deploy/cuda-compatibility/)确定兼容组合；不要退回 CPU torch 并继续宣称 GPU 部署成功。

实际 GPU 运算检查：

```bash
python - <<'PY'
import sys, torch
print(sys.version)
print(sys.executable)
print(torch.__version__, torch.version.cuda)
assert torch.cuda.is_available(), 'CUDA unavailable'
print(torch.cuda.get_device_name(0))
x = torch.randn(512, 512, device='cuda')
y = x @ x
torch.cuda.synchronize()
assert torch.isfinite(y).all()
print('CUDA_COMPUTE_OK')
PY
```

停止条件：`pip check`、CUDA 运算或真实权重检查失败时，不启动正式服务。PyTorch wheel 通常提供所需 CUDA 用户态库；是否另外安装系统 CUDA Toolkit 取决于是否编译扩展，本接口不要求先自行编译 CUDA。

## 5. 传输校验与真实推理检查

从项目根目录校验本轮新增文件：

```bash
sha256sum -c competition_api/SHA256SUMS.txt
python -m competition_api verify --package /srv/datasets/dev100-images
```

原完整包的 `完整项目SHA256SUMS.txt` 可另用于原发布文件的传输校验；本轮未修改原权重或原代码，所以它仍对应原发布文件，不覆盖新增文件。若传输工具转换了换行或改动内容，先调查校验差异，不跳过校验。

运行真实权重合成问题检查：

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python -m scripts.validate_competition_api --package /srv/datasets/dev100-images --output competition_api/validation/linux-4090-real-smoke.json
```

该命令需要 `httpx`（已在依赖中）；不需要 pytest。输出路径须是新文件。应有 `passed=true`、七项 HTTP 200、正确 GPU、`base_load_count=1`。只用了两张小图与合成问题，不能据此推断完整开发集准确率或最大图像性能。后续还需外网和网站 smoke/full 检查。更大图片会耗时更多，`max_image_pixels` 的上限会影响细小目标信息；调整后重新验证延迟和开发集效果。

## 6. 启动独立 API

队伍自己生成并保存模型 Key，例如 `python -c "import secrets; print(secrets.token_urlsafe(32))"`（仅在可信私有终端执行，不复制输出到报告或仓库）。服务终端交互输入：

```bash
read -rs -p 'MODEL_API_KEY: ' MODEL_API_KEY; echo
export MODEL_API_KEY
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
python -m competition_api serve --package /srv/datasets/dev100-images --host 127.0.0.1 --port 9001
```

模型预热完成后才会开始接收请求。另一个终端激活同一环境并输入同一 Key：

```bash
read -rs -p 'MODEL_API_KEY: ' MODEL_API_KEY; echo
export MODEL_API_KEY
python -m competition_api check --origin http://127.0.0.1:9001 --package /srv/datasets/dev100-images --all-types
```

前台命令只用于首次排错。正式运行采用 `competition_api/deploy/starvision-eval.service.example`，由维护者修改实际账号、目录、解释器和 `EnvironmentFile` 后安装到 systemd。使用权限受控的 `/etc/starvision-eval.env` 存放 `MODEL_API_KEY=真实密钥`（不含 `Bearer `），不要把它放进项目包；服务环境文件与模型 Key 原始值仅在本队私有系统保存。确认服务账号能读取项目/图片并使用 GPU。

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now starvision-eval
sudo systemctl status starvision-eval --no-pager
sudo journalctl -u starvision-eval -n 50 --no-pager
```

上述命令以维护者已经安装并修改好 unit 为前提。`Restart=on-failure` 能在进程退出后重启，不等于能自动修复网络或活着但卡住的 CUDA 工作。`inference_timeout`、`model_not_ready` 后先保留摘要并检查资源，再执行 `sudo systemctl restart starvision-eval`；不要在评测中反复重启。一次只运行一个 API 实例。

## 7. 获取公网 HTTPS 地址

先确定实验室网络条件，再选一种部署方式。

### A. 4090 主机可以接受公网入站

由队伍提供域名、正确 DNS、到此主机的端口映射/公网 IP，并放行 Caddy 所需 TCP 80/443。修改 `competition_api/deploy/Caddyfile.example`，让 Caddy 反代 `127.0.0.1:9001`。不用直接公开 9001。

配置安装后：

```bash
sudo caddy validate --config /etc/caddy/Caddyfile
sudo systemctl reload caddy
```

Caddy 安装按 [官方安装说明](https://caddyserver.com/docs/install)选择实际发行版；域名与公开可达端口满足条件时，Caddy 能自动管理证书，见 [HTTPS 反代说明](https://caddyserver.com/docs/quick-starts/reverse-proxy)。示例中的响应头超时 115 秒配合 API 的 110 秒时限。

### B. 4090 在校园/实验室内网，队伍有公网中继

模型与图片继续留在 4090；队伍自有公网主机配置域名＋Caddy，反代目标改为公网主机的 `127.0.0.1:19001`。在 GPU 主机建立反向 SSH 转发：

```bash
ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -R 127.0.0.1:19001:127.0.0.1:9001 relay-user@YOUR_RELAY_HOST
```

应由维护者配置独立 SSH 身份、端口限制和隧道常驻/断线重连。中继只转发请求与答案，图片包无需放在中继。中继主机不是主办方网站服务器。

没有公网入站和中继时，可考虑主办方示例 README 的 ngrok 路径；用 [ngrok 官方指南](https://ngrok.com/docs/getting-started/)设置隧道，然后执行 `ngrok http 9001`。公网地址与限额以账号实际显示为准。正式运行前必须从测评服务器能够访问的外部网络验收；隧道名称或本机能打开网页不等于测评服务器可达。

## 8. 从当前电脑验收公网与提交网站

GPU 服务已经独立常驻后，在 Windows 电脑进入项目根目录，使用相同模型 Key 检查真实公网 origin：

```powershell
$secureModelKey = Read-Host 'MODEL_API_KEY' -AsSecureString
$env:MODEL_API_KEY = [System.Net.NetworkCredential]::new('', $secureModelKey).Password
& 'D:\anaconda3\envs\starvision\python.exe' -m competition_api check --origin 'https://YOUR_REAL_DOMAIN' --package 'D:\Datasets\rsu-dev100\dev100-images' --all-types
```

HTTP 本地检查成功不代表 HTTPS 验收完成；上述检查必须返回健康和预测 JSON，不能是 HTML、重定向、自签名证书或隧道提示页。

checker 对 `127.0.0.1`、`localhost` 和 `::1` 自动绕过环境代理，避免本机 API 被全局代理转发；公网 HTTPS 检查仍尊重环境代理设置。若公网返回代理错误页，检查该终端的代理路由，而不是修改模型权重。

通过后在任意联网电脑打开 [测评网站](https://47-85-21-127.sslip.io/)：

1. 用主办方队伍登录令牌登录。
2. Endpoint 只填 `https://YOUR_REAL_DOMAIN`，不附加 `/v1/predict`、`/healthz`、查询参数或末尾斜杠。
3. 模型 API Key 填本队服务端使用的原始值，不加 `Bearer `；不是网站登录令牌或 ngrok authtoken。
4. 先提交 8 题 smoke，等待运行完成，检查超时、缺失预测和答案格式；失败先修复。
5. 再提交 100 题 full。按 2026-10-08 页面，smoke 每队每天最多 10 次，full 最多 2 次，按 UTC 日期重置（北京时间 08:00）；入队后失败也计数，实际限额以网站为准。

排队及运行期间：4090 主机不能关机、休眠或断网；模型 API、Caddy/隧道、中继也要持续在线。部署常驻完成后，浏览器电脑可以关机或断网，主办方服务器仍可调用 API；不要把隧道留在浏览器电脑上作为唯一中转。

正式比赛另有图片包和 dataset_id，收到后先校验整个正式包，再更换 `--package`、重启并复验；不要因开发集分数正常就宣称正式客观分已完成。

## 9. 验收状态与排错

| 状态/错误 | 含义与下一步 |
| --- | --- |
| 协议合成测试通过 | 只证明接口逻辑，不证明真实 CUDA 和模型正确率 |
| 本机真实合成检查通过 | 只证明当前 Windows/5060 和所测小图链路，不能代替 Linux/4090 验收 |
| 4090 真实合成检查通过 | 才能进入公网验收，仍没有主办方分数 |
| 401 | 服务端、检查终端、网站输入的 Key 不一致 |
| 400 | 请求版本、题型、字段或约束不合法 |
| 422 | 图片编号、哈希、大小、原图尺寸不匹配 |
| 502 invalid_model_answer | 模型输出不满足作答格式，不能按默认值替代；检查约束与真实模型行为 |
| 503 model_busy | 已有预测运行；不要同时用本地 checker 和网站 full |
| 503 model_not_ready | 先查 CUDA/超时日志，按运行恢复流程重启 |
| 504 inference_timeout | 超过 110 秒，CUDA 工作可能仍未结束；服务停止接单，先定位再重启 |
| 公网 HTML/502/证书失败 | 查 DNS、Caddy、隧道、中继或校园网络出口 |
| 网站 smoke/full 完成 | 才能报告该次开发评测结果；不是正式赛成绩 |
