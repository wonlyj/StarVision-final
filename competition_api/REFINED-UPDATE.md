# 第四轮之后的 API 候选：部署、验证与回退

本候选以第四轮 full100 的 **17.6 分**版本为基线，只修改 `competition_api/`。模块、权重、配置、依赖均未修改，没有多模块融合，没有题号、图片编号或标准答案查表。

变化区域题保留原来的第一遍变化描述；明确方位直接作答。没有明确方位时，由同一个变化描述 LoRA 再生成一次带位置要求的描述，仍不明确才执行原来的标签约束解码。增加 `lower half of the scene` 等整图方位解析，参照物的相对方位不能直接当成整图标签。

定位题识别更多长描述的目标引导语，在目标完整、方位明确、后文为邻域信息时精简输入，适配现有定位头的 32 词窗口。大图始终先做整图推理；仅当题干有唯一明确的整图方位、最长边超过 1792 像素且没有旋转 EXIF 时，再对含重叠边界的区域做一次同一定位头推理。局部框恢复原图偏移与尺度；只有局部的模型预测置信度比整图高超过 0.1，才采用局部结果。这个置信度不是官方 IoU，不能据此认定得分提高。

本地验证：84 项测试通过；现有权重在 RTX 5060 上完成 100 个真实开发请求和 8 次合成 HTTP 协议检查。基础感知、高分辨率推理的 50 个答案与第四轮相同；变化题原先正确的 14 个答案保持相同。没有标准定位框，不能计算本候选的官方 IoU 或新成绩；GPU、平台和输入变化仍须通过 4090 上的 smoke 与网站 full 验证。

交付包不含私人题目、日志、权重或密钥。诊断默认关闭；启用后最多保存 256 行、8 MB，同时记录整图/局部输入、置信度、最终选择及变化描述的补充输出。本次保留此前所有交付包，回退目标是本次更新前的第四轮版本。

## 1. Windows 上传新包

第四轮 full100 日志已经另存到 Windows。确认没有网站测评正在运行，再在 PowerShell 执行：

```powershell
& {
    $ErrorActionPreference = 'Stop'
    scp 'D:\StarVision-完整项目\competition_api\deploy\starvision-api-refined-20261010.tar.gz' lxb@10.20.7.124:/home/lxb/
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
sv_archive=/home/lxb/starvision-api-refined-20261010.tar.gz
test -f "$sv_archive"
test -x "$sv_python"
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
print('REFINED_ARCHIVE_VERIFIED')
PY
mkdir -p /home/lxb/starvision-api-backups
sv_backup=$(mktemp -d /home/lxb/starvision-api-backups/refined-api-XXXXXXXX)
tar -czf "$sv_backup/competition_api.before.tar.gz" competition_api
printf '%s\n' "$sv_backup" > /home/lxb/starvision-api-backups/last-refined-api-backup.txt
echo "第四轮版本备份：$sv_backup"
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
    target = directory / ('private-inference-traces.before-refined-' + stamp + '-' + uuid.uuid4().hex[:8] + '.jsonl')
    source.rename(target)
    print('旧记录已保留为:', target.name)
marker = directory / 'diagnostics.enabled'
with marker.open('xb'):
    pass
marker.chmod(0o600)
print('REFINED_DIAGNOSTICS_ENABLED；现在可在网站运行8题smoke')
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
    $svTrace = 'C:\Users\Administrator\Desktop\starvision-refined-smoke-traces.jsonl'
    if (Test-Path -LiteralPath $svTrace) { throw '目标日志已存在，请换一个新名字' }
    scp lxb@10.20.7.124:/media/lxb/StarVision-deploy/StarVision/competition_api/validation/private-inference-traces.jsonl $svTrace
    if ($LASTEXITCODE -ne 0) { throw '复制失败，请保留Linux上的日志' }
}
```

full100 前重新运行第 3 节，旧 smoke 日志会改名保留。完成 full 后同样关闭诊断，将复制目标改为 `starvision-refined-full100-traces.jsonl`，并保存网站结果。诊断仅记录成功作答；核对网站 audit 的 100 个成功题号及私人日志的 100 个唯一题号。测评运行期间不要更新、重启服务或移动日志。

## 4. 回退第四轮 17.6 分版本

确认没有测评在运行，再执行。脚本保留候选日志，恢复本次更新前 API；不会重启隧道，也不更换密钥。

```bash
bash <<'BASH'
set -euo pipefail
umask 077
cd /media/lxb/StarVision-deploy/StarVision
sv_backup=$(cat /home/lxb/starvision-api-backups/last-refined-api-backup.txt)
test -f "$sv_backup/competition_api.before.tar.gz"
sudo systemctl stop starvision-eval.service
rm -f -- competition_api/validation/diagnostics.enabled
if [ -f competition_api/validation/private-inference-traces.jsonl ]; then
  if [ -L competition_api/validation/private-inference-traces.jsonl ]; then
    echo '日志不是安全的普通文件，请停止并反馈'
    exit 1
  fi
  sv_trace_backup=$(mktemp "$sv_backup/refined-traces-before-rollback-XXXXXXXX.jsonl")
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

回退后若只检查接口，运行第 3 节后再次移除诊断开关。原有第四轮交付包也保留为 `deploy/starvision-api-grounding-candidate-20261009.tar.gz`。
