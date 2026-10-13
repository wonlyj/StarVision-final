# 定位输入候选版本：更新、smoke、回退

本包在第三轮已验证的 targeted 版本上，只调整定位题的输入；变化题、单图问答及选择题逻辑保持原样。模块、权重、配置和虚拟环境均未修改，没有多模块融合，没有题号或图片答案查表。

第三轮官方 smoke 的两个变化题均正确；两个定位题仍错误，且官方 IoU 都是 0。框发生变化说明输入已经影响模型，不能据此认定定位已经正确。

候选修改：当英文长描述超过定位头的 32 词窗口，且首句完整描述目标及明确的整图方位、后面是可识别的邻域描述时，保留首句的目标指代表达，去除 `The target is` 等引导语；其他描述继续保留原文。大图按比例缩小，最长边最多 896 像素（由现有 `max_image_pixels=802816` 导出），不裁图。定位头仍返回归一化 xyxy，API 按请求的原图宽高转换为像素坐标。

本地 66 项测试通过；用现有权重完成真实 8 题 HTTP 回放和 8 次合成协议检查。两个变化答案仍是 `right`，其他非定位答案与第三轮相同。两个定位框的中心回到题干所述的方位，第二题落在左下草坪附近。没有标准框，不能计算官方 IoU，也不能保证 100 题会提分；缩小图片可能损失小目标细节。本包是待网站 smoke 验证的候选，保留第三轮 targeted 包及本次备份。

私人诊断仍是默认关闭、256 条/8 MB。它记录定位的完整描述、实际输入、原图/模型尺寸、是否精简；不记录密钥，不包含标准答案。私人文件不在交付压缩包中。

## 1. Windows 上复制日志和新包

先保留 Linux 上的第三轮私人日志，再上传候选包。下面整个代码块在 Windows PowerShell 运行：

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $svTrace = 'C:\Users\Administrator\Desktop\starvision-smoke-round3-traces.jsonl'
    if (-not (Test-Path -LiteralPath $svTrace)) {
        scp lxb@10.20.7.124:/media/lxb/StarVision-deploy/StarVision/competition_api/validation/private-inference-traces.jsonl $svTrace
        if ($LASTEXITCODE -ne 0) { throw '日志复制失败，请保留Linux上的原件，暂不继续更新' }
    } else {
        Write-Host '本地第三轮日志已存在，保留原件'
    }
    scp 'D:\StarVision-完整项目\competition_api\deploy\starvision-api-grounding-candidate-20261009.tar.gz' lxb@10.20.7.124:/home/lxb/
    if ($LASTEXITCODE -ne 0) { throw '候选包传输失败，请停止' }
}
```

## 2. Linux 更新，只重启模型 API

确认没有正在运行的网站测评，再在 Linux 执行。无需复制完整项目、安装依赖、更换 API Key 或更新 Endpoint。不要重启 `starvision-quick-tunnel.service`。

```bash
bash <<'BASH'
set -euo pipefail
umask 077
cd /media/lxb/StarVision-deploy/StarVision
sv_python=/media/lxb/miniconda3/envs/starvision-eval/bin/python
sv_archive=/home/lxb/starvision-api-grounding-candidate-20261009.tar.gz
test -f "$sv_archive"
test -x "$sv_python"

"$sv_python" -B - "$sv_archive" <<'PY'
import hashlib
from pathlib import PurePosixPath
import sys, tarfile
with tarfile.open(sys.argv[1], 'r:gz') as archive:
    members = archive.getmembers()
    names = [m.name for m in members]
    if len(names) != len(set(names)):
        raise SystemExit('Duplicate archive paths')
    for member in members:
        p = PurePosixPath(member.name)
        if not member.isfile() or p.is_absolute() or '..' in p.parts or not member.name.startswith('competition_api/'):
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
print('GROUNDING_CANDIDATE_ARCHIVE_VERIFIED')
PY

mkdir -p /home/lxb/starvision-api-backups
sv_backup=$(mktemp -d /home/lxb/starvision-api-backups/grounding-candidate-XXXXXXXX)
tar -czf "$sv_backup/competition_api.before.tar.gz" competition_api
printf '%s\n' "$sv_backup" > /home/lxb/starvision-api-backups/last-grounding-candidate-backup.txt
echo "本次备份：$sv_backup"
sudo systemctl stop starvision-eval.service
rm -f -- competition_api/validation/diagnostics.enabled
tar -xzf "$sv_archive" -C /media/lxb/StarVision-deploy/StarVision
sha256sum -c competition_api/SHA256SUMS.txt
sudo systemctl start starvision-eval.service
sudo systemctl is-active starvision-eval.service
echo '模型正在加载；等待下一节健康检查，不要重启隧道'
BASH
```

任何一步失败，暂不提交网站测评，保留错误输出；用下面的回退恢复更新前的版本。

## 3. 健康检查并开启新一轮诊断

检查时暂时关闭诊断；检查通过后旧文件会改名保留，再打开新日志。网址是当前已知 Endpoint；若隧道进程之后重启过，请先确认其新地址。

```bash
bash <<'BASH'
set -euo pipefail
umask 077
cd /media/lxb/StarVision-deploy/StarVision
sv_python=/media/lxb/miniconda3/envs/starvision-eval/bin/python
rm -f -- competition_api/validation/diagnostics.enabled
systemctl is-active starvision-eval.service starvision-quick-tunnel.service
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
    raise SystemExit('模型尚未就绪；保留日志并停止网站提交')
PY
  "$sv_python" -B -m competition_api check \
    --origin https://linear-soa-limit-performer.trycloudflare.com \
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
    target = directory / ('private-inference-traces.before-grounding-' + stamp + '-' + uuid.uuid4().hex[:8] + '.jsonl')
    source.rename(target)
    print('旧记录已保留为:', target.name)
marker = directory / 'diagnostics.enabled'
with marker.open('xb'):
    pass
marker.chmod(0o600)
print('GROUNDING_DIAGNOSTICS_ENABLED；现在可在网站运行8题smoke')
PY
BASH
```

先运行一次网站 smoke，保存成绩、predictions、audit 与私人日志。官方定位得分/IoU 才是判断候选是否改善的证据。变化两题应继续正确；若定位仍无改善或其他题退步，反馈结果并按第 4 节回退。不要因为框移动、方位合理或 HTTP 成功就认定提分。

明天 full 选用 smoke 更好的版本，并先重新准备干净日志；若回退，按 `TARGETED-UPDATE.md` 第 2 节准备。每个版本均支持记录完整开发请求；日志只写成功作答，256 是行数上限而不是唯一题数，应同时核对网站 audit。不要在 full 运行期间切换版本、移动日志或重启服务。

测评完成后关闭诊断；复制的文件名使用新名字，保留第三轮原件：

```bash
cd /media/lxb/StarVision-deploy/StarVision
rm -f -- competition_api/validation/diagnostics.enabled
```

```powershell
scp lxb@10.20.7.124:/media/lxb/StarVision-deploy/StarVision/competition_api/validation/private-inference-traces.jsonl 'C:\Users\Administrator\Desktop\starvision-grounding-candidate-smoke-traces.jsonl'
if ($LASTEXITCODE -ne 0) { throw '复制失败，请保留Linux上的日志' }
```

## 4. 回退本次候选，保留第三轮变化题改善

只恢复本次更新前的 API，不恢复最早的实验包。确认无网站测评运行，再执行：

```bash
bash <<'BASH'
set -euo pipefail
cd /media/lxb/StarVision-deploy/StarVision
sv_backup=$(cat /home/lxb/starvision-api-backups/last-grounding-candidate-backup.txt)
test -f "$sv_backup/competition_api.before.tar.gz"
sudo systemctl stop starvision-eval.service
rm -f -- competition_api/validation/diagnostics.enabled
if [ -f competition_api/validation/private-inference-traces.jsonl ]; then
  if [ -L competition_api/validation/private-inference-traces.jsonl ]; then
    echo '日志不是安全的普通文件，请停止并反馈'
    exit 1
  fi
  sv_trace_backup=$(mktemp "$sv_backup/candidate-traces-before-rollback-XXXXXXXX.jsonl")
  cp -- competition_api/validation/private-inference-traces.jsonl "$sv_trace_backup"
  echo "候选日志另存为：$sv_trace_backup"
fi
tar -xzf "$sv_backup/competition_api.before.tar.gz" -C /media/lxb/StarVision-deploy/StarVision
rm -f -- competition_api/validation/diagnostics.enabled
sudo systemctl start starvision-eval.service
sudo systemctl is-active starvision-eval.service
echo '已回退更新前版本；等待模型加载，再做健康检查'
BASH
```

回退会恢复备份里的私人日志版本，脚本先另存当前候选日志；同时建议复制到 Windows 便于分析。Quick Tunnel 和密钥均保持原状态。
