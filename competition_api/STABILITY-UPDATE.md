# 裁剪与候选选择稳定性更新（2026-10-11）

本轮是可在 4090 上验证的候选；此前部署版本的官方 full100 总分为 18.4，定位 0.4。此新版本尚无官方成绩。本机已完成测试、真实权重回放和捕获 Linux 粗框对照；后者是在 Windows 上固定日志中的 Linux 粗框，再对新裁剪做真实推理，不代表已经在 Linux 运行新代码。

仍仅修改 `competition_api/`，不改原模块、基座、权重、配置和外部验证脚本，不训练、不融合其他模块、不按题号或人工坐标作答，不新增部署依赖。

改动：在区域上下文补全、低置信恢复中增加向外对齐的实际裁剪（8/16/32 原图像素网格）；候选必须通过原置信度与方位/重叠门槛，并得到另一幅不同窗口预测的 IoU ≥ 0.6 支持。置信度门槛没有降低。若物体细化的置信度增益小于 0.1，须保持与粗框 IoU ≥ 0.6；对已交叉核验的恢复目标，最后一次细化始终须保持 IoU ≥ 0.6。返回其中一幅真实预测框，不平均坐标、不强制缩框。最多 10 次同一定位头。

车辆、梯形草坪在两组粗框对照中输出一致，人工近似 IoU 分别约 0.510、0.553；人工框不是官方金标，不能据此宣布新增两题判对。灰船 `RSU_B_0097` 的 Windows 框与上一版完全相同；Linux 粗框对照的框同样保持原路径。其他定位仍有不少错误，不能保证正式测评提分。

先查看 [新候选 25 题图页](validation/grounding-review-stability-20261011/index.html)和 [本轮诊断报告](validation/stability-20261011/STABILITY-REVIEW.md)。新包使用独立名字，旧包 `starvision-api-local-focus-20261010.tar.gz` 不覆盖。只需要上传新包和 SHA-256 文件，无需复制完整项目或数据集。更新期间停止模型服务，备份后替换，检查后再测评。API Key 不变；保持 Quick Tunnel 进程运行，Endpoint 无需更换。

## 1. Windows 上传新包

上轮 smoke 与 full100 日志已经拆分保留在 Windows。确认没有网站测评正在运行，再在 PowerShell 执行：

```powershell
& {
    $ErrorActionPreference = 'Stop'
    scp 'D:\StarVision-完整项目\competition_api\deploy\starvision-api-stability-20261011.tar.gz' 'D:\StarVision-完整项目\competition_api\deploy\starvision-api-stability-20261011.tar.gz.sha256' lxb@10.20.7.124:/home/lxb/
    if ($LASTEXITCODE -ne 0) { throw '候选包传输失败，请停止' }
}
```

## 2. Linux 备份并更新模型 API

无需复制完整项目、安装依赖、重新生成 API Key 或修改 Endpoint。只重启 `starvision-eval.service`，不要重启 `starvision-quick-tunnel.service`。

```bash
bash <<'BASH'
set -euo pipefail
umask 077
cd /media/lxb/StarVision-deploy/StarVision
sv_python=/media/lxb/miniconda3/envs/starvision-eval/bin/python
sv_archive=/home/lxb/starvision-api-stability-20261011.tar.gz
test -f "$sv_archive"
test -x "$sv_python"
( cd /home/lxb && sha256sum -c starvision-api-stability-20261011.tar.gz.sha256 )
"$sv_python" -B - "$sv_archive" <<'PY'
import hashlib, sys, tarfile
from pathlib import PurePosixPath
with tarfile.open(sys.argv[1], 'r:gz') as archive:
    members = archive.getmembers()
    names = [member.name for member in members]
    if len(names) != len(set(names)):
        raise SystemExit('Duplicate archive paths')
    for member in members:
        path = PurePosixPath(member.name)
        if not member.isfile() or path.is_absolute() or '..' in path.parts or not member.name.startswith('competition_api/'):
            raise SystemExit('Unsafe or out-of-scope archive path')
    manifest = archive.extractfile('competition_api/SHA256SUMS.txt').read().decode('utf-8')
    expected = {}
    for line in manifest.splitlines():
        digest, name = line.split('  ', 1)
        if name.startswith('competition_api/'):
            expected[name] = digest
    if set(names) != set(expected) | {'competition_api/SHA256SUMS.txt'}:
        raise SystemExit('Archive files do not match API manifest')
    for name, digest in expected.items():
        if hashlib.sha256(archive.extractfile(name).read()).hexdigest() != digest:
            raise SystemExit('Archive SHA-256 mismatch: ' + name)
print('STABILITY_ARCHIVE_VERIFIED')
PY
mkdir -p /home/lxb/starvision-api-backups
sv_backup=$(mktemp -d /home/lxb/starvision-api-backups/stability-api-XXXXXXXX)
tar -czf "$sv_backup/competition_api.before.tar.gz" competition_api
printf '%s\n' "$sv_backup" > /home/lxb/starvision-api-backups/last-stability-api-backup.txt
echo "更新前版本备份：$sv_backup"
sudo systemctl stop starvision-eval.service
rm -f -- competition_api/validation/diagnostics.enabled
tar -xzf "$sv_archive" -C /media/lxb/StarVision-deploy/StarVision
sha256sum -c competition_api/SHA256SUMS.txt
sudo systemctl start starvision-eval.service
sudo systemctl is-active starvision-eval.service
echo '等待下一节健康检查，不要重启隧道'
BASH
```

任一步失败，保留错误输出并停止网站提交；按第 4 节恢复更新前版本。不要重复执行本节，以免将候选自身作为回退基线。

## 3. 确认当前 Endpoint、检查接口、准备新日志

脚本从当前隧道进程的日志读取地址，避免使用旧 Endpoint。模型检查期间关闭诊断；通过后将旧日志改名保留，再开启干净日志。

```bash
bash <<'BASH'
set -euo pipefail
umask 077
cd /media/lxb/StarVision-deploy/StarVision
sv_python=/media/lxb/miniconda3/envs/starvision-eval/bin/python
rm -f -- competition_api/validation/diagnostics.enabled
systemctl is-active starvision-eval.service starvision-quick-tunnel.service
sv_pid=$(systemctl show starvision-quick-tunnel.service -p MainPID --value)
test "$sv_pid" != 0
sv_endpoint=$(
  sudo journalctl -u starvision-quick-tunnel.service -b "_PID=$sv_pid" --no-pager |
  "$sv_python" -B -c 'import re,sys; urls=re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com",sys.stdin.read()); sys.exit("当前进程没有网址，请停止并反馈状态") if not urls else print(urls[-1])'
)
printf '\n当前 Endpoint：%s\n\n' "$sv_endpoint"
(
  set -a
  . /home/lxb/.config/starvision-eval/service.env
  set +a
  "$sv_python" -B - <<'PY'
import os, time, urllib.request
key = os.environ['MODEL_API_KEY']
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
for attempt in range(60):
    try:
        request = urllib.request.Request('http://127.0.0.1:9001/healthz', headers={'Authorization': 'Bearer ' + key})
        with opener.open(request, timeout=2) as response:
            if response.code == 200:
                print('LOCAL_HEALTH_READY')
                break
    except (OSError, TimeoutError):
        pass
    time.sleep(1)
else:
    raise SystemExit('模型尚未就绪，请保留状态输出并停止网站提交')
PY
  "$sv_python" -B -m competition_api check \
    --origin "$sv_endpoint" \
    --package /media/lxb/StarVision-deploy/datasets/dev100-images \
    --all-types
)
"$sv_python" -B - <<'PY'
from datetime import datetime, timezone
from pathlib import Path
import uuid
from competition_api.diagnostics import MAX_TRACE_ROWS, MAX_TRACE_BYTES
assert MAX_TRACE_ROWS == 256 and MAX_TRACE_BYTES == 8 * 1024 * 1024
directory = Path('competition_api/validation')
directory.mkdir(exist_ok=True)
if directory.is_symlink():
    raise SystemExit('诊断目录不能是符号链接')
source = directory / 'private-inference-traces.jsonl'
if source.is_symlink():
    raise SystemExit('已有诊断日志不能是符号链接')
if source.exists():
    if not source.is_file():
        raise SystemExit('诊断日志不是普通文件')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    target = directory / ('private-inference-traces.before-stability-' + stamp + '-' + uuid.uuid4().hex[:8] + '.jsonl')
    source.rename(target)
    print('旧记录已保留为:', target.name)
marker = directory / 'diagnostics.enabled'
with marker.open('xb'):
    pass
marker.chmod(0o600)
print('STABILITY_DIAGNOSTICS_ENABLED；现在可在网站运行8题smoke')
PY
BASH
```

先运行 8 题 smoke，保留网站成绩、predictions、audit。变化题已有的正确答案应继续保持；定位是否改善要看官方 IoU。smoke 正常后再运行 full100，以完整成绩判断候选：smoke 两个定位题没有改善，不足以证明其他 23 题也无改善；但也不能据此宣称会提分。没有 full 额度时先保留 smoke 证据，不重复提交 full。

smoke 完成后关闭诊断：

```bash
cd /media/lxb/StarVision-deploy/StarVision
rm -f -- competition_api/validation/diagnostics.enabled
```

将日志用新名字复制到 Windows，避免覆盖历史原件：

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $svTrace = 'C:\Users\Administrator\Desktop\starvision-stability-smoke-traces.jsonl'
    if (Test-Path -LiteralPath $svTrace) { throw '目标日志已存在，请换一个新名字' }
    scp lxb@10.20.7.124:/media/lxb/StarVision-deploy/StarVision/competition_api/validation/private-inference-traces.jsonl $svTrace
    if ($LASTEXITCODE -ne 0) { throw '复制失败，请保留Linux上的日志' }
}
```

full100 前重新运行第 3 节，旧 smoke 日志会改名保留。完成 full 后同样关闭诊断，将复制目标改为 `starvision-stability-full100-traces.jsonl`，并保存网站结果。诊断仅记录成功作答；核对网站 audit 的 100 个成功题号及私人日志的 100 个唯一题号。测评运行期间不要更新、重启服务或移动日志。

## 4. 回退本次更新前版本

确认没有测评在运行，再执行。脚本保留候选日志，恢复本次更新前 API；不会重启隧道，也不更换密钥。

```bash
bash <<'BASH'
set -euo pipefail
umask 077
cd /media/lxb/StarVision-deploy/StarVision
sv_backup=$(cat /home/lxb/starvision-api-backups/last-stability-api-backup.txt)
test -f "$sv_backup/competition_api.before.tar.gz"
sudo systemctl stop starvision-eval.service
rm -f -- competition_api/validation/diagnostics.enabled
if [ -f competition_api/validation/private-inference-traces.jsonl ]; then
  if [ -L competition_api/validation/private-inference-traces.jsonl ]; then
    echo '日志不是安全的普通文件，请停止并反馈'
    exit 1
  fi
  sv_trace_backup=$(mktemp "$sv_backup/stability-traces-before-rollback-XXXXXXXX.jsonl")
  cp -- competition_api/validation/private-inference-traces.jsonl "$sv_trace_backup"
  echo "候选日志另存为：$sv_trace_backup"
fi
tar -xzf "$sv_backup/competition_api.before.tar.gz" -C /media/lxb/StarVision-deploy/StarVision
rm -f -- competition_api/validation/diagnostics.enabled
sudo systemctl start starvision-eval.service
sudo systemctl is-active starvision-eval.service
echo '已恢复更新前 API；等待模型加载，再运行第3节的接口检查'
BASH
```

回退后若只检查接口，运行第 3 节后再次移除诊断开关。更早的第四轮交付包保留为 `deploy/starvision-api-grounding-candidate-20261009.tar.gz`。
