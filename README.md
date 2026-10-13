# StarVision（星瀚智算）

本 Git 仓库保存项目源码、配置和部署说明；基础模型、模块权重、图片包与私人诊断结果保留在部署机器上，不上传到 GitHub。已经包含权重的本地完整目录可直接按照下文安装环境并运行；克隆源代码仓库后，需先按模型恢复说明补齐模型文件。正式比赛的版本与图片包切换见 [正式部署与版本冻结](competition_api/FORMAL-FREEZE.md)。

StarVision 是面向遥感影像理解与太空智算场景的多模态智能分析系统。系统以共享多模态基座、任务编排器和独立遥感专家模块为核心，提供变化检测、变化描述、图像描述、视觉问答、视觉定位、目标计数、场景分类与语义分割八类可视化能力；洪涝灾损变化描述作为变化描述能力的专项应用扩展，保留独立的数据治理、训练与冻结测试代码。

项目包含完整后端、前端、任务编排、模块推理、训练与超参数搜索、公开数据集评测、压力测试和结果证据。系统运行与指标计算均不依赖在线大模型接口。

## 目录结构

```text
StarVision/
├── backend/                 # FastAPI 控制面、任务持久化与单加速器工作进程
├── configs/                 # 系统配置与各模块训练搜索空间
├── datasets/                # 数据集目录规范与准备说明
├── docs/                    # 架构、模块、接口、复现与评测说明
├── evaluation/              # 全量评测入口、协议、清单、结果与证据
├── frontend/                # React/TypeScript 源码、静态资源与构建产物
├── models/                  # 共享基础模型目录（模型文件通过外部模型包恢复）
├── modules/                 # 八个系统模块及洪涝灾损变化描述扩展
├── orchestrator/            # 意图识别、计划生成、依赖绑定与结果聚合
├── scripts/                 # 启动、资源测量、清单生成与一致性校验工具
├── shared/                  # 跨模块共享实现
└── tests/                   # 系统集成与回归测试
```

## 项目与模型下载

百度网盘共享目录名为 `StarVision`，其中提供两种下载方式：

- 分享链接：[StarVision 项目与模型文件](https://pan.baidu.com/s/1BSMZWs0DbAnEmOwxI2KA1A?pwd=cmnd)
- 提取码：`cmnd`

| 网盘中的目录 | 内容 | 使用方式 |
| --- | --- | --- |
| `StarVision-模型权重文件` | 基础模型、八个系统模块及洪涝扩展的权重与相关配置 | 已有源代码目录时，下载此目录补齐模型文件 |
| `StarVision-完整项目` | 源代码、前后端、训练与评测代码、结果证据及全部上述模型文件 | 下载后作为完整项目根目录使用，无需重复下载权重目录 |

两种方式任选其一。源代码目录中的 `weights/README.md` 是下载说明，不是模型参数；未恢复模型文件时，不能直接执行真实模型推理。

若使用独立权重目录，请将其中的 `models/` 和 `modules/` 合并到已有项目根目录，保留同名目录下原有的源代码，不要用整个权重目录替换整个代码目录。合并后，模型文件应位于以下相对路径，而不是多套一层 `StarVision-模型权重文件/`：

```text
models/Qwen2-VL-2B-Instruct/config.json
models/Qwen2-VL-2B-Instruct/model.safetensors.index.json
modules/change_captioning/weights/lora_adapter/adapter_config.json
modules/flood_change_captioning/weights/evidence_head.safetensors
```

独立权重目录附带 `模型文件清单.json` 与 `SHA256SUMS.txt`；完整项目附带 `完整项目文件清单.json` 与 `完整项目SHA256SUMS.txt`，用于检查下载完整性。运行环境优先使用接收方已有的 Conda 或其他 Python 环境，并按照下文检查其与项目依赖的兼容性。

## 首次使用：环境与运行前提

**优先检查并复用已有环境。** 首次使用前，确认模型文件完整，检查已有 Python 环境与 `requirements.txt` 的兼容性及 CUDA 可用性；仅在需要时补充依赖或使用独立环境。项目目录可以放在任意可读写位置，不依赖开发者电脑的盘符、用户名或 Conda 安装路径。

- 推荐 Python 3.11，优先复用符合项目依赖约束的已有环境。
- 真实模型推理须具备与项目量化配置兼容的 NVIDIA GPU、驱动及 CUDA 版 PyTorch；应在该环境中确认 `torch.cuda.is_available()` 为 `True`。仅安装 CPU 版 PyTorch 不满足默认真实推理路径的要求。
- 优先检查已有 CUDA 版 PyTorch 与驱动是否兼容；确有缺失或不兼容时，再由环境维护者确认依赖调整方案。
- `frontend/dist/` 已包含构建后的可视化页面，正常运行不需要 Node.js。只有修改前端源码并重新构建时才需要 Node.js。
- 部分文本评测指标需要 Java；运行相关指标前应确认 `java -version` 可用。仅打开可视化界面不需要执行全量评测。
- 项目目录须允许写入运行数据，默认服务端口为 8000。

### Windows：优先使用已有 Conda 或其他 Python 环境

在项目根目录打开 PowerShell，先激活准备使用的 Conda 或其他虚拟环境，再检查解释器、现有依赖和项目依赖约束：

```powershell
python --version
python -c "import sys; print(sys.executable)"
python -m pip check
python -m pip install --dry-run -r requirements.txt
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('PyTorch CUDA:', torch.version.cuda)"
```

以上检查分别用于确认 Python 版本及其实际路径、已安装包之间的依赖一致性、`requirements.txt` 所需的安装或版本调整计划，以及 PyTorch 的 CUDA 可用性。其中：

- `pip check` 只检查已安装包声明的依赖关系，不能单独证明环境满足项目的 `requirements.txt`。
- `pip install --dry-run -r requirements.txt` 只展示解析和安装计划，不实际安装、升级或卸载软件包；可能访问软件源、下载包或元数据并使用缓存。若环境中的 pip 不支持此选项，请由环境维护者使用支持该选项的 pip 进行检查。
- 若计划显示 `Would install ...`，应先审阅缺失包及可能的版本替换，尤其是 PyTorch、Transformers、NumPy 等基础依赖；不要直接在多人共用环境中执行整体升级。
- 依赖声明与版本检查通过后，仍需核验关键模块导入、CUDA 和模型文件。依赖解析不能代替驱动、二进制兼容性及真实推理验证。

若检查通过，可直接复用该环境，不必新建虚拟环境。若仅缺少依赖，在确认安装计划不会影响环境中其他应用后，再使用该环境的 `python -m pip install -r requirements.txt` 安装，并重新执行 `python -m pip check`；如存在难以兼容的版本约束，使用独立环境隔离依赖。

检查通过后，显式指定所选环境的解释器执行启动入口检查：

```powershell
# 使用上述检查通过的已激活环境。
$projectPython = (Get-Command python -ErrorAction Stop).Source
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch-starvision-real.ps1 -PythonExe "$projectPython" -ValidateOnly
```

环境与模型文件准备完成后，去掉 `-ValidateOnly` 可启动服务。`-PythonExe` 指定的是实际 `python.exe` 文件，不是环境文件夹。

如果希望以后从资源管理器直接双击启动，也可以在 Windows“用户环境变量”中配置：

| 变量名 | 变量值 |
| --- | --- |
| `STARVISION_PYTHON` | 本机已安装项目依赖的 `python.exe` 的完整路径 |

该路径由接收方实际安装位置决定，不应使用开发者电脑的路径，也不要给环境变量值额外加引号。保存后应重新打开终端或重新登录，使启动进程读取到新变量。配置此变量是可选方案，不是运行项目的强制要求。

Windows 启动器选择解释器的实际优先级如下：

1. 调用 PowerShell 脚本时显式传入的 `-PythonExe`。
2. 项目根目录的 `.venv\Scripts\python.exe`。
3. 当前进程继承的 `STARVISION_PYTHON` 环境变量。
4. `PATH` 中可找到的 `python`。

因此，项目内已有 `.venv` 时，它优先于 `STARVISION_PYTHON`。如需明确覆盖选择，应使用 `-PythonExe`。

### Windows：按需使用项目内虚拟环境（备选）

仅在没有合适的现有环境，或现有环境存在不宜调整的依赖冲突时，采用此方案。在项目根目录打开 PowerShell。若已安装 Python 3.11 及 Windows Python 启动器，可创建项目内环境：

```powershell
py -3.11 -m venv .venv
```

若没有 `py` 命令，请改用本机 Python 3.11 解释器运行 `-m venv .venv`。创建后，先使用 `.\.venv\Scripts\python.exe -m pip` 安装适合本机的 CUDA 版 PyTorch，再执行：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('PyTorch CUDA:', torch.version.cuda)"
```

启动脚本会自动发现项目中的 `.venv\Scripts\python.exe`。采用这种方式时，**不需要配置 `STARVISION_PYTHON` 用户环境变量，也不需要先激活虚拟环境**。

## 启动可视化系统

### Windows 一键启动

完成环境安装和模型恢复后，双击项目根目录的 **`启动StarVision真实模型.cmd`**。它调用 `scripts/launch-starvision-real.ps1`，启动 FastAPI 接口进程和真实模型工作进程，由 FastAPI 同源提供预构建前端，并尝试在默认浏览器打开：

```text
http://127.0.0.1:8000/
```

该脚本只适用于 Windows；它不会自动创建 Python 环境、安装依赖或下载模型。双击启动所使用的环境来自上述解释器查找规则，不一定与某个已打开的 Conda 终端相同。

如需先检查启动入口，可在项目根目录运行：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch-starvision-real.ps1 -ValidateOnly
```

**`-ValidateOnly` 仅检查必要入口文件、Python 可执行性和后端模块导入，不代表 CUDA、全部权重或八模块真实推理已经通过验证。** 模型恢复与 CUDA 检查仍需单独完成。页面打开后还应检查工作进程就绪接口 `http://127.0.0.1:8000/api/v1/health/ready`；页面可访问不等同于真实模型已经就绪。

如 8000 端口被占用，可以通过 PowerShell 指定其他端口，例如：

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch-starvision-real.ps1 -ApiPort 8001
```

### Linux：优先使用已有环境并分别启动服务

Linux 不执行 `.cmd` 文件，也不使用 Windows 的用户环境变量配置。请优先激活本机已有的 Conda 或其他 Python 环境，并在项目根目录检查：

```bash
python --version
python -c "import sys; print(sys.executable)"
python -m pip check
python -m pip install --dry-run -r requirements.txt
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('PyTorch CUDA:', torch.version.cuda)"
```

检查方式与依赖调整原则同 Windows：先审阅解析计划，确认与现有用途兼容后再补充依赖，不默认重建环境或升级已有基础框架。若没有合适的现有环境，可按需创建并激活独立环境：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
# 按目标平台安装兼容的 CUDA 版 PyTorch 后，再安装项目依赖。
python -m pip install -r requirements.txt
python -m pip check
```

在终端一中启动接口和页面服务：

```bash
export STARVISION_BACKEND_DATA_ROOT=backend/runtime-data
export STARVISION_BACKEND_ALLOWED_ORIGINS=http://127.0.0.1:8000
export STARVISION_CODE_IDENTITY=starvision
python -m uvicorn backend.api.main:app --host 127.0.0.1 --port 8000
```

另开终端二，进入同一个项目根目录，重新激活与终端一相同的 Python 环境，并使用同一数据目录启动工作进程：

```bash
export STARVISION_BACKEND_DATA_ROOT=backend/runtime-data
export STARVISION_BACKEND_ALLOWED_ORIGINS=http://127.0.0.1:8000
export STARVISION_CODE_IDENTITY=starvision
python -m backend.worker.main --mode real --config configs/default.yaml
```

两个命令都是前台运行，应保持两个终端打开；结束使用时分别按 `Ctrl+C`。随后在该电脑的浏览器访问 `http://127.0.0.1:8000/`。若服务运行在无桌面的远程 Linux 服务器，可从客户端通过 SSH 本地端口转发访问，例如在客户端执行 `ssh -L 8000:127.0.0.1:8000 用户名@服务器地址`，再打开客户端浏览器；不要把远端的 `127.0.0.1` 当作客户端可直接访问的服务器地址。

### 前端源码构建

仅修改前端源码时需要重新构建。在已安装 Node.js 的环境中执行：

```bash
cd frontend
npm ci
npm run build
```

## 训练与评测

- 各模块训练入口、搜索空间与模型选择规则见 [训练与超参数搜索策略](docs/training-strategies.md)。
- 公开数据集全量评测、压力测试和资源测量命令见 [评测说明](evaluation/README.md)。
- 结果文件与指标口径的对应关系见 [评测结果与证据索引](docs/evaluation-and-evidence.md)。
- 数据准备、目录映射和防泄漏原则见 [数据集说明](datasets/README.md)。

变化检测模块输出背景/变化二分类结果；道路与建筑变化统一计入“变化”类别。该口径与 LEVIR-MCI 原论文的三分类任务不同，复现和对比时应以 `evaluation/protocols/` 中的机器可读协议为准。

## 完整性校验

`PACKAGE_MANIFEST.json` 与 `SHA256SUMS.txt` 用于核验代码、配置、说明和前端构建产物在传输前后是否一致。评测生成目录不参与代码身份计算，避免运行后产生自引用变化。

```bash
python scripts/verify_package.py --verify-checksums
```
