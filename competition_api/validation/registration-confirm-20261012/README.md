# 4090 部署文件与登记基准核对

日期：2026-10-12。核对范围：5 个参赛权重文件、55 个推理源码/配置/模型辅助文件、去重后的架构参数量，以及正在运行的 `starvision-eval.service` 的项目目录、Python 环境和生效配置。

检查不修改项目源码、权重或配置，不重新加载 GPU 模型，不重启 API 或 Quick Tunnel，不输出 API Key。检查材料和 JSON 核对报告保存在 `/home/lxb/starvision-registration-check-20261012/`。

## 1. 在已经连接的 4090 Linux 终端创建核对材料目录

```bash
mkdir -p /home/lxb/starvision-registration-check-20261012
```

## 2. 在本机另开一个 Windows PowerShell 窗口，复制三个核对文件

本节在 Windows 运行，不是在 SSH 的 Linux 提示符里运行。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $svDirectory = 'D:\StarVision-完整项目\competition_api\validation\registration-confirm-20261012'
    $svCopyFiles = @(
        (Join-Path $svDirectory 'check_registration.py'),
        (Join-Path $svDirectory 'participating-weights.SHA256SUMS.txt'),
        (Join-Path $svDirectory 'inference-source-config.SHA256SUMS.txt')
    )
    foreach ($svFile in $svCopyFiles) {
        if (-not (Test-Path -LiteralPath $svFile -PathType Leaf)) { throw ('缺少核对材料：' + $svFile) }
    }
    scp @svCopyFiles 'lxb@10.20.7.124:/home/lxb/starvision-registration-check-20261012/'
    if ($LASTEXITCODE -ne 0) { throw '核对材料复制失败，请停止' }
    Write-Output 'REGISTRATION_CHECK_FILES_COPIED'
}
```

这只复制核对材料到用户目录，不覆盖 `StarVision` 项目文件，也不会传输密钥。两份基准清单的 SHA-256 固定在核对脚本中，脚本会先验证清单本身没有改变。

## 3. 返回 4090 Linux 终端运行核对

```bash
bash <<'BASH'
set -euo pipefail
cd /media/lxb/StarVision-deploy/StarVision

/media/lxb/miniconda3/envs/starvision-eval/bin/python -B \
  /home/lxb/starvision-registration-check-20261012/check_registration.py \
  --project /media/lxb/StarVision-deploy/StarVision \
  --check-service starvision-eval.service
BASH
```

权重校验会完整读取约 4 GB 的模型文件，需要等待磁盘读取完成。随后只读取 safetensors 的张量头信息，并在 CPU 上加载约 1040 万参数的定位头，不占用额外显存。

## 4. 判断结果

应全部出现以下成功标志：

```text
WEIGHTS_HASH_OK: 5/5
SOURCE_CONFIG_HASH_OK: 55/55
TOTAL_UNIQUE_PARAMETERS=2301948812
TOTAL_UNIQUE_PARAMETERS_B=2.301948812
PARAMETER_COUNTS_OK
SERVICE_CONFIG_OK
REGISTRATION_CHECK_PASSED
```

完整参数分项应为：

| 部分 | 参数量 |
| --- | ---: |
| 共享 Qwen2-VL-2B 基座，计算一次 | 2,208,985,600 |
| Visual QA LoRA | 73,859,072 |
| Change Captioning LoRA | 8,716,288 |
| Visual Grounding Head | 10,387,852 |
| 去重合计 | 2,301,948,812 |

这是模型架构参数量，不是 INT4 压缩后的显存占用，也不是仅单次激活模块的参数量。

脚本同时输出 `MODEL_API_STARTED` 等信息和 `AUDIT_REPORT` 的完整保存路径。把这些输出及最后的成功/失败标志反馈给我即可。不要发送 `service.env`、`/proc/.../environ` 内容或 API Key。

若出现 `FILE_DIFFERENT_OR_MISSING`、`FAILED`、`NOT_PASSED`，表示尚不能确认一致。先保留输出；不要为通过检查而直接覆盖权重、配置或修改基准清单。脚本会保留匹配结果及不同文件的期望/实际哈希，以便进一步分析。

## 核对结论的范围

全部通过表示 **4090 当前磁盘中的登记范围文件与本地基准逐字节一致**，且当前模型 API 进程的目录、Python 环境、配置入口和环境覆盖后的配置与该基准相符。它不会自动执行“冻结”，也不检查正式图片包、公网连通性或官方得分。

文件校验无法直接读取已加载到显存中的模型内容。如果最近一次替换源码或权重后没有重启模型 API，需另行核实进程启动顺序；此脚本会显示模型 API 启动时间，但不会替你重启服务。

正式图片包接入和其他部署准备完成后，应在首次正式 smoke/full 前确认最终版本；如果之后改动了登记范围内的文件，必须重新核算并使用最终版本的信息填写登记材料。不要继续沿用已经不匹配的本地哈希。

## 本地已完成的验证

本核对脚本已在 Windows 的 StarVision Python 环境中执行过文件比对和 CPU 参数统计，结果为 5/5、55/55、2,301,948,812，全部通过。当前服务检查分支只能在 Linux 执行，4090 上的实际结论以你运行第 3 节后的输出为准。
