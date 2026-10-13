# 完整 100 题开发评测的私人诊断

此文件对应仅扩容的历史包。真实 smoke 输入的针对性改进已与扩容合并，后续使用 [TARGETED-UPDATE.md](TARGETED-UPDATE.md) 和新包即可，不必先部署本文件的仅扩容包。

API 每次都会收到问题正文；日志开关决定是否在本机保存它。旧回退包最多保存 64 条/2 MB，不能保存一次 full 的全部 100 题。本更新只把容量提高到 256 条/8 MB，给预检和重试留空间；不改变模型作答、模块路由、提示词、权重或环境。

已核对本机 smoke 文件：8 条记录、8 个唯一题号，全部含问题正文。本次日志更新仍默认关闭、不记录鉴权信息，仅记录成功完成模型作答的请求。记录中的 `answer` 是本系统的预测，不是主办方标准答案。诊断仅用于开发评测，正式评测前关闭开关。

## 1. 今天可先传输、更新

把新的 `starvision-api-dev100-diagnostics-20261009.tar.gz` 复制到 Linux 的 `/home/lxb/`。旧的实验包和回退包都保留，不覆盖。Windows PowerShell：

```powershell
scp 'D:\StarVision-完整项目\competition_api\deploy\starvision-api-dev100-diagnostics-20261009.tar.gz' lxb@10.20.7.124:/home/lxb/
if ($LASTEXITCODE -ne 0) { throw '传输失败，请改用移动硬盘或已有传输工具' }
```

确认没有正在运行的网站评测，执行下面的更新脚本。只重启模型 API；不要重启 Quick Tunnel。Endpoint、API Key 无须更换，不必复制整个项目或重新安装环境。

```bash
bash <<'BASH'
set -euo pipefail
umask 077
cd /media/lxb/StarVision-deploy/StarVision
sv_python=/media/lxb/miniconda3/envs/starvision-eval/bin/python
sv_archive=/home/lxb/starvision-api-dev100-diagnostics-20261009.tar.gz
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
print('DEV100_ARCHIVE_VERIFIED')
PY

mkdir -p /home/lxb/starvision-api-backups
sv_backup=$(mktemp -d /home/lxb/starvision-api-backups/dev100-diagnostics-XXXXXXXX)
tar -czf "$sv_backup/competition_api.before.tar.gz" competition_api
printf '%s\n' "$sv_backup" > /home/lxb/starvision-api-backups/last-dev100-diagnostics-backup.txt
echo "本次备份：$sv_backup"
sudo systemctl stop starvision-eval.service
rm -f -- competition_api/validation/diagnostics.enabled
tar -xzf "$sv_archive" -C /media/lxb/StarVision-deploy/StarVision
sha256sum -c competition_api/SHA256SUMS.txt
"$sv_python" -B - <<'PY'
from competition_api.diagnostics import MAX_TRACE_ROWS, MAX_TRACE_BYTES
assert MAX_TRACE_ROWS == 256 and MAX_TRACE_BYTES == 8 * 1024 * 1024
print('诊断容量：256 条 / 8 MB；当前开关已关闭')
PY
sudo systemctl start starvision-eval.service
sudo systemctl is-active starvision-eval.service
echo '更新完成；模型加载完毕后，再按下一节准备 full'
BASH
```

若脚本失败，先停止提交测评，反馈不含密钥的错误。必要时恢复本次更新前的 API：

```bash
bash <<'BASH'
set -euo pipefail
cd /media/lxb/StarVision-deploy/StarVision
sv_backup=$(cat /home/lxb/starvision-api-backups/last-dev100-diagnostics-backup.txt)
test -f "$sv_backup/competition_api.before.tar.gz"
sudo systemctl stop starvision-eval.service
rm -f -- competition_api/validation/diagnostics.enabled
tar -xzf "$sv_backup/competition_api.before.tar.gz" -C /media/lxb/StarVision-deploy/StarVision
sudo systemctl start starvision-eval.service
BASH
```

## 2. 明天在 full 开始前执行

先用 `sudo journalctl -u starvision-eval.service -n 40 --no-pager` 确认 `Application startup complete`。下面的脚本先关闭诊断、检查公网，再把旧 smoke 日志改名保留，最后开启一个新的日志文件。不要在网站 full 运行期间移动日志。

```bash
bash <<'BASH'
set -euo pipefail
cd /media/lxb/StarVision-deploy/StarVision
sv_python=/media/lxb/miniconda3/envs/starvision-eval/bin/python
rm -f -- competition_api/validation/diagnostics.enabled
systemctl is-active starvision-eval.service starvision-quick-tunnel.service
(
  set -a
  . /home/lxb/.config/starvision-eval/service.env
  set +a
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
    target = directory / ('private-inference-traces.before-full-' + stamp + '-' + uuid.uuid4().hex[:8] + '.jsonl')
    source.rename(target)
    print('旧记录已保留为:', target.name)
marker = directory / 'diagnostics.enabled'
with marker.open('xb'):
    pass
marker.chmod(0o600)
print('FULL_DIAGNOSTICS_ENABLED；现在可在网站启动一次 full')
PY
BASH
```

若 Quick Tunnel 进程此前发生过重启，当前网址可能已变化，先确认当前 Endpoint 后替换命令里的网址。日志开关本身不需要重启任何服务。

## 3. full 完成后关闭、核对、复制

等待网站显示 full 完成，然后执行：

```bash
bash <<'BASH'
set -euo pipefail
cd /media/lxb/StarVision-deploy/StarVision
rm -f -- competition_api/validation/diagnostics.enabled
/media/lxb/miniconda3/envs/starvision-eval/bin/python -B - <<'PY'
import json
from collections import Counter
from pathlib import Path
p = Path('competition_api/validation/private-inference-traces.jsonl')
if not p.is_file():
    raise SystemExit('没有日志：请反馈开关与测评执行情况')
rows = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
official = [r for r in rows if str(r.get('item_id', '')).startswith('RSU_')]
unique = {r['item_id'] for r in official}
print('记录总数:', len(rows))
print('RSU 唯一题号数:', len(unique))
print('问题正文记录数:', sum(bool(r.get('question')) for r in official))
print('模块记录数:', dict(Counter(r['module'] for r in official)))
print('日志大小:', p.stat().st_size, '字节')
if len(unique) != 100:
    print('尚未确认收齐100题；保留日志并同时反馈网站audit，不要覆盖或重复提交猜测')
PY
BASH
```

256 条是日志行数上限，重试可让同一个题号出现多次；100 个唯一题号才是本次 full 收齐的主要检查。题目编号检查针对当前 RSU 开发集。遇到推理失败、磁盘写入失败或达到容量上限，诊断文件可能不完整，应同时核对网站 audit。

复制回 Windows 后，把它和明天的成绩、predictions、audit 一起交给我分析：

```powershell
scp lxb@10.20.7.124:/media/lxb/StarVision-deploy/StarVision/competition_api/validation/private-inference-traces.jsonl 'C:\Users\Administrator\Desktop\starvision-dev-full100-traces.jsonl'
if ($LASTEXITCODE -ne 0) { throw '复制失败，请保留Linux上的日志' }
```

旧 smoke 原件不会被删除；私人日志不加入部署包，也不要发送 `service.env` 或 API Key。
