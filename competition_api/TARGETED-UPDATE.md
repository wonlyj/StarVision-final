# 基于真实8题的API改进与完整采集

本包合并针对性改进和256条/8 MB诊断容量，无需先部署旧的仅扩容包。只覆盖competition_api中的代码、测试与说明；不修改模块、权重、配置、环境或前后端。不查题号/图片答案表，不用标准答案，不融合多个模块。

定位改进：真实请求把目标放在长坐标说明后的Description段。此前定位头的32词窗口被格式说明占满，实际目标被截断；现在提取目标段并保留邻域文字，不改变视觉编码和归一化xyxy到原图像素的换算。

变化改进：标准变化区域题使用原变化描述LoRA生成自然描述；只转换唯一且明确的整图方位为允许标签。无明确方位、冲突方位、相对参照物方位或未提供的标签，均回退到原来的精确标签解码，仍只使用同一适配器。普通单图题、双图短文本和未知区域标签保持原方式。明确描述生成一次，回退会生成两次；不增加模型或专家。

诊断默认关闭，记录预测及原变化描述、转换标签、回退标记，不记录鉴权数据；私人文件不入部署包。日志只保存成功作答的请求。它不含主办方标准答案，不能作为准确率验证。

本地已用真实GPU和现有权重回放开发输入，并验证HTTP兼容性；官方成绩尚未验证。小规模输入适配修复不保证100题提高分数，明天应先smoke、再full，并同时保留成绩、predictions、audit和私人诊断。

## 1. 今天可先传输、更新

把新的 `starvision-api-targeted-20261009.tar.gz` 复制到 Linux 的 `/home/lxb/`。旧的实验包和回退包都保留，不覆盖。Windows PowerShell：

```powershell
scp 'D:\StarVision-完整项目\competition_api\deploy\starvision-api-targeted-20261009.tar.gz' lxb@10.20.7.124:/home/lxb/
if ($LASTEXITCODE -ne 0) { throw '传输失败，请改用移动硬盘或已有传输工具' }
```

确认没有正在运行的网站评测，执行下面的更新脚本。只重启模型 API；不要重启 Quick Tunnel。Endpoint、API Key 无须更换，不必复制整个项目或重新安装环境。

```bash
bash <<'BASH'
set -euo pipefail
umask 077
cd /media/lxb/StarVision-deploy/StarVision
sv_python=/media/lxb/miniconda3/envs/starvision-eval/bin/python
sv_archive=/home/lxb/starvision-api-targeted-20261009.tar.gz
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
print('TARGETED_ARCHIVE_VERIFIED')
PY

mkdir -p /home/lxb/starvision-api-backups
sv_backup=$(mktemp -d /home/lxb/starvision-api-backups/targeted-api-XXXXXXXX)
tar -czf "$sv_backup/competition_api.before.tar.gz" competition_api
printf '%s\n' "$sv_backup" > /home/lxb/starvision-api-backups/last-targeted-api-backup.txt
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
sv_backup=$(cat /home/lxb/starvision-api-backups/last-targeted-api-backup.txt)
test -f "$sv_backup/competition_api.before.tar.gz"
sudo systemctl stop starvision-eval.service
rm -f -- competition_api/validation/diagnostics.enabled
tar -xzf "$sv_backup/competition_api.before.tar.gz" -C /media/lxb/StarVision-deploy/StarVision
sudo systemctl start starvision-eval.service
BASH
```

## 2. 明天先准备采集，再运行网站 smoke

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
print('TARGETED_DIAGNOSTICS_ENABLED；现在先在网站启动8题smoke')
PY
BASH
```

若 Quick Tunnel 进程此前发生过重启，当前网址可能已变化，先确认当前 Endpoint 后替换命令里的网址。日志开关本身不需要重启任何服务。

## 3. 检查 smoke 后继续 full

网站 smoke 完成后，先确认 audit 的8题都成功，再看本机诊断。此时保持开关开启，不必重启服务或移动日志，随后同一版本运行 full；容量足以保存8题smoke、100题full和通常的预检/重试。不要因为合成HTTP通过就认定官方判对。

```bash
cd /media/lxb/StarVision-deploy/StarVision
/media/lxb/miniconda3/envs/starvision-eval/bin/python -B - <<'PY'
import json
from pathlib import Path
p=Path('competition_api/validation/private-inference-traces.jsonl')
rows=[json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
print('smoke记录数:',len(rows))
for row in rows:
    info=row.get('grounding') or {}
    change=row.get('change_region') or {}
    print(row['item_id'],row['module'],'unknown=',info.get('unknown_count'),
          'derived_label=',change.get('derived_label'),'fallback=',change.get('used_fallback'))
PY
```

定位题的 `grounding.expression` 应从真正目标开始，不再包含 `Given ... pixel` 和 `[xmin,...]` 的格式说明；邻域很长时仍可能显示 `truncated=true`，关键是目标已经进入前32词。变化题若 `derived_label` 为空且 `used_fallback=true`，表示没有从描述中获得唯一明确方位，已经使用同一适配器回退作答，并非接口失败。

若 smoke 请求失败，先保留网站audit与日志并反馈，暂停 full。若8题成功，随后在网站运行一次 full。网站的官方判对结果才用于比较是否提分。保持相同Endpoint、Key和API版本，避免边测边更新。

## 4. full 完成后关闭、核对、复制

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
print('按运行请求前缀计数:', dict(Counter(str(r['request_id']).split(':',1)[0] for r in official)))
print('日志大小:', p.stat().st_size, '字节')
if len(unique) != 100:
    print('尚未确认收齐100题；保留日志并同时反馈网站audit，不要覆盖或重复提交猜测')
PY
BASH
```

256 条是日志行数上限，重试可让同一个题号出现多次；100 个唯一题号才是本次 full 收齐的主要检查。题目编号检查针对当前 RSU 开发集。遇到推理失败、磁盘写入失败或达到容量上限，诊断文件可能不完整，应同时核对网站 audit。

复制回 Windows 后，把它和明天的成绩、predictions、audit 一起交给我分析：

```powershell
scp lxb@10.20.7.124:/media/lxb/StarVision-deploy/StarVision/competition_api/validation/private-inference-traces.jsonl 'C:\Users\Administrator\Desktop\starvision-targeted-smoke-full100-traces.jsonl'
if ($LASTEXITCODE -ne 0) { throw '复制失败，请保留Linux上的日志' }
```

旧 smoke 原件不会被删除；私人日志不加入部署包，也不要发送 `service.env` 或 API Key。
