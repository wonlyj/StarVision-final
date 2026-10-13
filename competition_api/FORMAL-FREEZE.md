# Git 版本登记、正式图片包切换与冻结

适用日期：2026-10-13。GitHub 仓库：`git@github.com:wonlyj/StarVision-final.git`，私有。最终承诺书使用交付包 `VERSION-TO-FILL.txt` 中的实际 Git 提交号。

本次不修改参与答题的源码、提示词、路由、权重或配置内容。Git 包括现有推理源码和配置，保留文件原始字节；五个参赛权重不上传 GitHub，用 SHA-256 清单固定。55 个参赛推理源码/配置/模型辅助文件均对应同一个 Git 提交中的文件。其他系统源码仅供项目留档，不表示它们都参与本次客观分。

部署只将模型服务启动参数中的 `--package` 改为正式包的实际目录，保留其余参数，重启 `starvision-eval.service`。现有隧道继续运行，Endpoint 和 API Key 保持原值。无需重新安装环境、复制权重或整个完整项目，不在 Linux 上连接 GitHub，也不传输 GitHub SSH 私钥。

当前经网站验证的 Endpoint：`https://thompson-blind-envelope-cocktail.trycloudflare.com`。若运行本指南前地址已变化，先反馈新地址；不要为了通过检查修改交付包中的基准。

## 1. 在 4090 Linux SSH 终端创建接收目录

```bash
mkdir -p /home/lxb/starvision-formal-freeze-20261013
chmod 700 /home/lxb/starvision-formal-freeze-20261013
```

## 2. 在 Windows PowerShell 复制冻结材料

这一步在 Windows 运行；交付包保存 Git 源码快照、实际提交号、核对工具与两个已核对的基准清单，不含模型权重、图片或 API Key。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $svBase = 'D:\StarVision-完整项目\competition_api\deploy'
    $svFiles = @(
        (Join-Path $svBase 'starvision-final-formal-freeze-20261013.tar.gz'),
        (Join-Path $svBase 'starvision-final-formal-freeze-20261013.tar.gz.sha256')
    )
    foreach ($svFile in $svFiles) {
        if (-not (Test-Path -LiteralPath $svFile -PathType Leaf)) { throw ('缺少交付文件：' + $svFile) }
    }
    scp @svFiles 'lxb@10.20.7.124:/home/lxb/starvision-formal-freeze-20261013/'
    if ($LASTEXITCODE -ne 0) { throw '复制失败，请停止' }
    Write-Output 'FORMAL_FREEZE_FILES_COPIED'
}
```

## 3. 返回 Linux：校验图片及现有模型，再准备切换

```bash
bash <<'BASH'
set -euo pipefail
cd /home/lxb/starvision-formal-freeze-20261013
sha256sum -c starvision-final-formal-freeze-20261013.tar.gz.sha256
if [ -e release/prepared.json ] || [ -e release/FINAL-FREEZE.json ]; then
  echo '已有切换准备或冻结记录，请继续下一节，不要重复本节'
  exit 1
fi
mkdir -p release
tar --no-same-owner --no-same-permissions \
  -xzf starvision-final-formal-freeze-20261013.tar.gz -C release
chmod 700 release
/media/lxb/miniconda3/envs/starvision-eval/bin/python -B \
  release/freeze_formal.py prepare \
  --project /media/lxb/StarVision-deploy/StarVision
BASH
```

工具自动在 `/media/lxb/StarVision-deploy/datasets/rsu-formal800-v3` 和 `/datasets/rsu-formal800-v3` 中寻找唯一的 `manifest.json` + `assets/` 图片包，支持复制时保留外层 `unpacked/`。若路径不在这两处，将上述命令最后补充 `--package /实际/图片包目录`。不存在或发现多个候选时停止，不猜测。

本节比对 55 个 Git 固定文件、5 个权重、有效配置和当前开发包健康接口；逐一校验 1000 个正式图片的 SHA-256，并比对 Windows 已验证正式包的清单哈希。生成只改 `--package` 的服务覆盖文件，关闭开发诊断开关但保留原件；不启用服务变更。会完整读取图片和权重，耗时取决于磁盘速度。

全部通过后最后应出现 `FORMAL_CUTOVER_PREPARED`，以及识别出的 `FORMAL_PACKAGE` 路径。失败时先保留输出，不执行下一节，也不更改基准哈希。

## 4. 安装覆盖文件，只重启模型 API

```bash
bash <<'BASH'
set -euo pipefail
sv_release=/home/lxb/starvision-formal-freeze-20261013/release
sv_override=/etc/systemd/system/starvision-eval.service.d/90-starvision-formal800.conf
test -f "$sv_release/prepared.json"
test -f "$sv_release/90-starvision-formal800.conf"
if sudo test -e "$sv_override"; then
  echo '正式包覆盖文件已存在；若已完成重启，请直接执行第 5 节，不要重复安装'
  exit 1
fi
sudo install -d -m 755 /etc/systemd/system/starvision-eval.service.d
sudo install -m 644 "$sv_release/90-starvision-formal800.conf" "$sv_override"
sudo systemctl daemon-reload
sudo systemctl restart starvision-eval.service
echo 'FORMAL_MODEL_API_RESTARTED'
BASH
```

本节无需重启 `starvision-quick-tunnel.service`。重启模型 API 后，它会在启动阶段再校验图片并加载原有权重；第 5 节自动等待就绪。首次切换前不得运行正式网站测评。

## 5. 验证公网正式包接口并生成最终冻结记录

```bash
bash <<'BASH'
set -euo pipefail
/media/lxb/miniconda3/envs/starvision-eval/bin/python -B \
  /home/lxb/starvision-formal-freeze-20261013/release/freeze_formal.py record \
  --project /media/lxb/StarVision-deploy/StarVision
systemctl is-active starvision-eval.service starvision-quick-tunnel.service
if systemctl is-active --quiet starvision-eval-awake.service; then
  echo 'AWAKE_PROTECTION_ACTIVE'
else
  echo 'AWAKE_PROTECTION_NOT_ACTIVE：请反馈，测试前需确认防休眠保护'
fi
BASH
```

本节确认新进程实际读取正式目录、`/healthz` 的 `dataset_id=rsu-formal800-v3`、API Key 与环境文件保持不变、隧道进程及网址保持不变。随后完成 8 次公网合成协议预测，并再次核对 5 个权重、55 个文件、参数量及有效配置。合成请求不是正式题，不消耗网站 smoke/full 额度，也没有官方得分。

成功时最后出现 `FORMAL_RELEASE_FREEZE_PASSED`。生成的 `/home/lxb/starvision-formal-freeze-20261013/release/FINAL-FREEZE.json` 记录实际 Git 提交号、数据包/服务/环境摘要与哈希；只保存密钥及环境文件的哈希，不保存密钥内容。文件设置为仅本人可读，但这不等于全系统禁止修改；冻结后的维护应恢复同一登记版本。另附的 `git-source.tar.gz` 是对应提交的离线源码快照，不要将其覆盖到权重目录，也无需解压到当前项目。

把终端的成功标志、`GIT_COMMIT`、`MODEL_API_PACKAGE`、`ENDPOINT`、`FREEZE_RECORD` 反馈给我；不要发送 API Key、环境文件或原始进程环境。若失败，保留当前状态；记录工具没有通过就不宣称冻结完成。公网检查失败细节保存在接收目录的 `public-check-failed.txt`，已将模型密钥替换为 `<REDACTED>`。

## 6. 承诺书中的版本与哈希

- 模型/系统名称：`StarVision（星瀚智算）`。
- 版本/提交号：交付包 `VERSION-TO-FILL.txt` 中的实际 Git 提交号；填写全长 40 位，若栏位较短可写前 12 位并在附页列出完整提交号和仓库地址。不能只填写会变化的 `main` 分支名。
- 权重/镜像 SHA-256：`930d9d3b841d170982c50e3e01a4eba5a13379ed4e55bc7714a0970ad59159c1`，注明这是五个参赛权重的 SHA-256 清单文件哈希，逐文件哈希另附 `participating-weights.SHA256SUMS.txt`。
- 代码、提示词及配置版本/SHA-256：同一 Git 提交号及 `a198a16b016ec3b58566fc52f78b83e8a5d3d4c14ffb2863e0d5dd263d719863`，注明后者是 55 个推理源码/配置/模型辅助文件的 SHA-256 清单文件哈希，逐文件哈希另附 `inference-source-config.SHA256SUMS.txt`。

Git 提交只固定其所跟踪的源码和配置，不包含五个大权重；登记必须保留相应权重哈希。冻结后不依据正式 smoke 的题目或反馈修改模型、代码、提示词、路由及关键配置；正式 smoke 与 full 使用同一冻结版本。地址或凭据在正式测试期间发生变化时按承诺书报备并留存记录。依据为桌面的《初赛正式客观分测试通知.pdf》第四部分和《07_参赛模型独立推理承诺与成绩确认书.pdf》第一页。

本指南与工具的本地语法/边界验证不能代替 Linux 的真实运行；正式部署和冻结是否完成，以第 5 节及网站实际接入结果为准。
