# 第二轮退步后的回退与开发诊断

第一轮总分 13.6，第二轮 12.4；变化理解从 4/25 降至 1/25，其他三项不变。25 个定位框及其 IoU 完全一致，说明文本规范化并没有改变本次开发题的定位输出。不能把单元测试或合成 HTTP 通过解释为准确率改善。

本包只修改 `competition_api/`：撤销区域单字母映射与扩展提示，恢复第一轮变化描述适配器的原提示和原标签解码；保留现有定位输入处理供诊断，不宣称它已提分。模块、权重、配置、前后端和环境不变，不融合专家，不根据题目编号查答案。

诊断默认关闭；启用后只在本机保存请求正文的指定字段、作答和定位输入统计，不读取或记录 Authorization、API Key、Cookie，也不发送到其他服务。最多 64 条、2 MB，Linux 日志权限为 600。开关和日志均在 `competition_api/validation/`。

## 1. 复制新回退包

新文件：`D:\StarVision-完整项目\competition_api\deploy\starvision-api-recovery-20261009.tar.gz`，复制到 Linux 的 `/home/lxb/`。旧的 `starvision-api-update-20261009.tar.gz` 保留作历史证据，不要再次部署它。

Windows PowerShell（也可以用移动硬盘复制同一文件）：

```powershell
scp 'D:\StarVision-完整项目\competition_api\deploy\starvision-api-recovery-20261009.tar.gz' lxb@10.20.7.124:/home/lxb/
if ($LASTEXITCODE -ne 0) { throw '传输失败，请改用移动硬盘或已有传输工具' }
```

## 2. 备份并更新 API

确认当前没有运行中的网站评测。只重启模型 API，不重启 `starvision-quick-tunnel.service`，Endpoint 和 API Key 无须更换。此脚本先检查包，备份第二轮状态，再覆盖 API 文件。必须看到所有 SHA-256 为成功、测试通过和服务 active；任何失败先停止提交并反馈不含密钥的错误。

```bash
bash <<'BASH'
set -euo pipefail
cd /media/lxb/StarVision-deploy/StarVision
sv_python=/media/lxb/miniconda3/envs/starvision-eval/bin/python
sv_archive=/home/lxb/starvision-api-recovery-20261009.tar.gz
test -f "$sv_archive"
test -x "$sv_python"
mkdir -p /home/lxb/starvision-api-backups
sv_backup=$(mktemp -d /home/lxb/starvision-api-backups/recovery-20261009-XXXXXXXX)

# 先检查压缩包路径和里面的 SHA-256，尚不停止服务或覆盖文件。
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
print('UPDATE_ARCHIVE_VERIFIED')
PY

tar -czf "$sv_backup/competition_api.before.tar.gz" competition_api
printf '%s\n' "$sv_backup" > /home/lxb/starvision-api-backups/last-api-backup.txt
echo "备份目录：$sv_backup"
sudo systemctl stop starvision-eval.service
tar -xzf "$sv_archive" -C /media/lxb/StarVision-deploy/StarVision
sha256sum -c competition_api/SHA256SUMS.txt
# 不为此次更新安装测试工具；已有 pytest 时再运行 Linux 单元测试。
if "$sv_python" -B -c "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('pytest') else 1)"; then
  PYTHONDONTWRITEBYTECODE=1 "$sv_python" -B -m pytest competition_api/tests -q --import-mode=importlib -p no:cacheprovider
else
  echo '此环境未安装 pytest，跳过 Linux 单元测试；继续执行必需的真实 HTTP 检查'
fi
sudo systemctl start starvision-eval.service
sudo systemctl is-active starvision-eval.service
echo 'API_RECOVERED；请继续执行健康检查，不要重启 Quick Tunnel'
BASH
```

## 3. 确认 ready 并检查公网

先确认服务完成模型加载：

```bash
sudo journalctl -u starvision-eval.service -n 40 --no-pager
```

出现 `Application startup complete` 后执行（下面的网址是最近一次确认的当前 Endpoint）：

```bash
bash <<'BASH'
set -euo pipefail
cd /media/lxb/StarVision-deploy/StarVision
set -a
. /home/lxb/.config/starvision-eval/service.env
set +a
/media/lxb/miniconda3/envs/starvision-eval/bin/python -B -m competition_api check \
  --origin https://linear-soa-limit-performer.trycloudflare.com \
  --package /media/lxb/StarVision-deploy/datasets/dev100-images \
  --all-types
BASH
```

应有 HEALTH_OK、8 行 PREDICT_OK 和 Protocol checks passed。该检查是合成题，不消耗官方网站额度，也不证明准确率恢复。

## 4. 开启一次开发 smoke 的私人诊断

API 已通过检查后执行。开关动态生效，不需要再次重启 API，更不能重启隧道。若旧诊断文件存在，先保留它并反馈，不覆盖已有记录。

```bash
bash <<'BASH'
set -euo pipefail
cd /media/lxb/StarVision-deploy/StarVision
if [ -e competition_api/validation/private-inference-traces.jsonl ]; then
  echo '已有诊断记录，请先保留它，暂不覆盖'
  exit 1
fi
umask 077
: > competition_api/validation/diagnostics.enabled
echo '诊断已启用：现在只运行一次网站的开发 smoke'
BASH
```

接着在网站运行一次开发 smoke。当前两次完整开发评测已使用，不必立即再次尝试 full；先获得真实输入，下一步有证据再决定如何改定位。若额度暂不可用，等待可用的开发评测；正式评测前应关闭本诊断开关。

smoke 完成后关闭开关并查看记录数量：

```bash
cd /media/lxb/StarVision-deploy/StarVision
rm -f -- competition_api/validation/diagnostics.enabled
/media/lxb/miniconda3/envs/starvision-eval/bin/python -B - <<'PY'
from pathlib import Path
import json
p = Path('competition_api/validation/private-inference-traces.jsonl')
if not p.is_file():
    raise SystemExit('没有诊断记录，请反馈 smoke 是否请求了当前 API')
rows = [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]
print('记录条数:', len(rows))
for r in rows:
    info = r.get('grounding') or {}
    print(r['item_id'], r['module'], 'tokens=', info.get('token_count'),
          'unknown=', info.get('unknown_count'), 'truncated=', info.get('truncated'))
PY
```

把 `competition_api/validation/private-inference-traces.jsonl` 复制回本机后交给我分析。它包含开发题原文和模型输入，按私人诊断文件保管，不要放进公开压缩包或发送 service.env。可以在 Windows PowerShell 用：

```powershell
scp lxb@10.20.7.124:/media/lxb/StarVision-deploy/StarVision/competition_api/validation/private-inference-traces.jsonl 'C:\Users\Administrator\Desktop\starvision-dev-smoke-traces.jsonl'
```

完整测评结果文件并不含题目正文；API 在评测时收到的正文中包含问题，所以这条私人诊断路径能补足目前缺失的证据。下一轮先检查实际题目规范化效果、未知词/截断、视觉特征和定位框对应关系，再讨论准确率改法，不继续凭合成测试猜测。

## 更新失败时恢复第二轮状态

保留现有两轮测评结果。下列仅用于恢复本次更新前的可运行代码，不保证提分，也不会重启隧道：

```bash
bash <<'BASH'
set -euo pipefail
cd /media/lxb/StarVision-deploy/StarVision
sv_backup=$(cat /home/lxb/starvision-api-backups/last-api-backup.txt)
test -f "$sv_backup/competition_api.before.tar.gz"
sudo systemctl stop starvision-eval.service
tar -xzf "$sv_backup/competition_api.before.tar.gz" -C /media/lxb/StarVision-deploy/StarVision
sudo systemctl start starvision-eval.service
sudo systemctl is-active starvision-eval.service
BASH
```
