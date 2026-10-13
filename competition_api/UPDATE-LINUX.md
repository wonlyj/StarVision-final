# 本轮 API 改进与 Linux 增量更新

> 历史实验记录：该单字母区域方案在第二轮 full100 中使变化得分从 1.6 降到 0.4，已撤销。现在请使用 [ROUND2-RECOVERY.md](ROUND2-RECOVERY.md) 中的新回退包，不再部署本页的旧包。旧压缩包保留用于追溯。

## 改动范围

仅修改或新增 `competition_api/` 内文件，不修改模块源码、权重、共享运行时、项目配置、前后端或虚拟环境。每题仍使用原来的单个任务模块，不增加专家融合或额外模型调用。

- 定位题去除可识别的操作/答案格式说明，保留目标类别、属性和空间关系。对常见中文表达进行保守英文规范化；不完整识别的目标描述保留，不把未知目标替换成某个默认类别。
- 双图变化区域题使用原变化描述适配器，把本题允许标签暂时表示为单字母选项，并严格映射回原标签。解释常见方向、先后影像及指定对象，不假定主办方未公布的网格边界。
- 其他题型保持原来的提示和解码方式。HTTP 协议、Bearer 鉴权、图片哈希校验、原图像素坐标、超时和并发限制保持兼容。
- `check --all-types` 增加变化区域及中文定位检查，正常双图包共 8 次合成预测，不消耗官方网站评测次数。

输入兼容性和真实 GPU 接口通过不代表正式准确率提升。主办方没有公开题目与标准框，这次不能在本地验证官方 IoU/正确率；需要部署后重新运行官方 smoke/full。

## 不需要重新安装或重新生成 Key

不需要复制完整项目，不需要重装 Conda 或依赖，不需要再次复制开发图片包。只复制增量压缩包。

模型服务重启即可加载新代码。不要重启 `starvision-quick-tunnel.service`，这样通常保持当前 Endpoint。既有 API Key 继续使用，无须生成新 Key，也无须重新在网站填写 Key。若 Quick Tunnel 自身重启并产生新网址，再更新网站 Endpoint。

## 1. 传输增量包

本地文件：`D:\StarVision-完整项目\competition_api\deploy\starvision-api-update-20261009.tar.gz`。

复制到 Linux：`/home/lxb/starvision-api-update-20261009.tar.gz`。可使用移动硬盘，也可在 Windows PowerShell 执行：

```powershell
scp 'D:\StarVision-完整项目\competition_api\deploy\starvision-api-update-20261009.tar.gz' lxb@10.20.7.124:/home/lxb/
if ($LASTEXITCODE -ne 0) { throw '传输失败，请改用移动硬盘或现有传输工具' }
```

此前新 SSH 连接出现过关闭错误；若仍出现，改用移动硬盘复制同一个压缩包即可，不需要换 Endpoint/Key 来解决 SSH 问题。

## 2. 备份、覆盖和文件验证

先确认网站当前没有正在运行的评测。以下操作只停止模型 API，隧道继续运行；更新期间网页访问可能暂时返回 502。

在 4090 Linux 的终端执行整个代码块。外层 `bash` 保证出现错误就停止这一段，保留原 SSH 会话。

```bash
bash <<'BASH'
set -euo pipefail
cd /media/lxb/StarVision-deploy/StarVision
sv_python=/media/lxb/miniconda3/envs/starvision-eval/bin/python
sv_archive=/home/lxb/starvision-api-update-20261009.tar.gz
test -f "$sv_archive"
test -x "$sv_python"
mkdir -p /home/lxb/starvision-api-backups
sv_backup=$(mktemp -d /home/lxb/starvision-api-backups/api-20261009-XXXXXXXX)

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
echo 'API_UPDATED；请继续执行健康检查，不要重启 Quick Tunnel'
BASH
```

必须看到 `UPDATE_ARCHIVE_VERIFIED`、所有 SHA-256 为 `OK` 和服务 `active`；若已有 pytest，测试也必须全部通过。任何失败都不要提交网站，先按下面回退或把不含密钥的报错反馈。

## 3. 本机和公网真实推理检查

等待日志中出现 `Application startup complete`：

```bash
sudo journalctl -u starvision-eval.service -n 50 --no-pager
```

然后在 Linux 执行。密钥仅加载到这一段子 Shell，不会打印：

```bash
bash <<'BASH'
set -euo pipefail
cd /media/lxb/StarVision-deploy/StarVision
set -a
. /home/lxb/.config/starvision-eval/service.env
set +a
/media/lxb/miniconda3/envs/starvision-eval/bin/python -B -m competition_api check \
  --origin http://127.0.0.1:9001 \
  --package /media/lxb/StarVision-deploy/datasets/dev100-images \
  --all-types
BASH
```

公网检查：在上述代码块中，把 `--origin` 改为当前隧道网址再执行。若网址仍为此前使用的地址，就是 `https://legislation-density-coupons-might.trycloudflare.com`。可以先用下面命令确认最新的隧道地址，无须重启隧道：

```bash
sudo journalctl -u starvision-quick-tunnel.service --no-pager | tail -n 100
```

正常结果为 `HEALTH_OK`、8 行 `PREDICT_OK` 和 `Protocol checks passed`。这只是合成题接入检查；通过后在网站先运行 smoke，再运行 full，并保留原 13.6 分结果供比较。网站完整开发集每日次数有限，若当日次数已用完，等额度重置后再比较，不反复提交。

## 出现错误时回退

以下恢复更新前的 API 文件和服务，不更换 Endpoint/Key。新增的独立辅助文件可以保留，恢复的旧 `model.py` 不会加载它。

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

接口可用与准确率是两项验收。若新 full 得分下降，应保留新结果并回退，不能把本地输入回归测试解释为已经提分。
