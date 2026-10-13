# 断网后核对当前 Endpoint，暂不切换图片包

按用户当前要求，保留模型 API 的 `--package`。第一部分只读取状态并检查现有 Endpoint；后面的恢复部分用于已确认旧域名单独解析失败时，仅重建 Quick Tunnel。两部分都不修改模型服务配置、不重启模型 API、不更新模型 API Key。

## 图片包与 Endpoint 的关系

- 当前 `competition_api serve --package` 只支持一个图片包目录，一个 `manifest.json` 对应一个 `dataset_id`。开发包与正式包可以同时保存在硬盘上，但当前进程一次只加载其中一个。
- 更换图片包是更换模型 API 读取图片的位置；它不要求重新生成 API Key，也不要求重启 Quick Tunnel。
- 断网不代表一定创建了新隧道。先读取当前隧道进程日志并实际检查；若当前 Endpoint 仍可访问，继续使用它。创建新的 Quick Tunnel 时，Cloudflare 会分配新的随机主机名。[Cloudflare 官方说明](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/)

## 在 4090 Linux SSH 终端完整运行

```bash
bash <<'BASH'
set -euo pipefail
sv_python=/media/lxb/miniconda3/envs/starvision-eval/bin/python
sv_project=/media/lxb/StarVision-deploy/StarVision
sv_tunnel_unit=starvision-quick-tunnel.service

systemctl --no-pager show starvision-eval.service "$sv_tunnel_unit" \
  -p ActiveState -p SubState -p MainPID -p NRestarts -p ExecMainStartTimestamp

sv_model_pid=$(systemctl show starvision-eval.service -p MainPID --value)
sv_tunnel_pid=$(systemctl show "$sv_tunnel_unit" -p MainPID --value)
if [ "$sv_model_pid" = 0 ] || [ "$sv_tunnel_pid" = 0 ]; then
  echo '服务未运行，请反馈上面的状态，先不要提交网站测试'
  exit 1
fi

sv_package=$(
  "$sv_python" -B - "$sv_model_pid" <<'PY'
from pathlib import Path
import sys
process = Path('/proc') / sys.argv[1]
argv = [value.decode('utf-8') for value in (process / 'cmdline').read_bytes().split(b'\0') if value]
package = None
for index, value in enumerate(argv):
    if value == '--package' and index + 1 < len(argv):
        package = argv[index + 1]
        break
    if value.startswith('--package='):
        package = value.split('=', 1)[1]
        break
if not package:
    raise SystemExit('当前模型进程没有可识别的 --package，请反馈服务状态')
path = Path(package)
if not path.is_absolute():
    path = (process / 'cwd').resolve() / path
print(path.resolve())
PY
)
printf '\n当前模型实际使用的图片包：%s\n' "$sv_package"

sv_endpoint=$(
  sudo journalctl -u "$sv_tunnel_unit" -b "_PID=$sv_tunnel_pid" --no-pager -o cat |
  "$sv_python" -B -c 'import re,sys; urls=re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com",sys.stdin.read()); sys.exit("当前隧道进程日志中没有 Endpoint，请反馈服务状态") if not urls else print(urls[-1])'
)
printf '\n当前 Endpoint：%s\n\n' "$sv_endpoint"

cd "$sv_project"
(
  set -a
  . /home/lxb/.config/starvision-eval/service.env
  set +a
  "$sv_python" -B - <<'PY'
import json
import os
import urllib.request
key = os.environ.get('MODEL_API_KEY', '')
if len(key) < 32:
    raise SystemExit('模型密钥未正确读取，请停止；不要发送密钥内容')
request = urllib.request.Request('http://127.0.0.1:9001/healthz', headers={
    'Authorization': 'Bearer ' + key,
    'Accept': 'application/json',
})
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(request, timeout=10) as response:
    result = json.load(response)
    print('LOCAL_HEALTH:', json.dumps({name: result.get(name) for name in ('status', 'protocol_version', 'dataset_id')}, ensure_ascii=False))
    if response.status != 200 or result.get('status') != 'ready' or result.get('protocol_version') != '2.0':
        raise SystemExit('本机模型 API 尚未就绪，请反馈输出')
PY
  "$sv_python" -B -m competition_api check \
    --origin "$sv_endpoint" \
    --package "$sv_package"
)
echo 'PUBLIC_ENDPOINT_CHECK_PASSED'
BASH
```

成功时会显示当前图片包目录、当前 Endpoint、`LOCAL_HEALTH`、`HEALTH_OK`、`PREDICT_OK`、`PUBLIC_ENDPOINT_CHECK_PASSED`。这是访问现有 API 的合成问题，既不提交网站测评，也不消耗网站 smoke/full 次数。

失败时保留报错输出，暂不盲目重启隧道或生成新地址。当前脚本的任何一步失败都会停止，未打印 `PUBLIC_ENDPOINT_CHECK_PASSED` 就不能认为检查通过。此检查需在 4090 上实际执行；本地语法检查不等于远端连通性已验证。

## 网站上如何测试

通过上面的检查后，把输出的 Endpoint 根地址填入测评网站，继续使用原来的模型 API Key。Endpoint 不加 `/healthz` 或 `/v1/predict`，也不附带 API Key。

Linux 向公网访问通过后，还需由测评网站实际验证其服务器到该 Endpoint 的访问。如果网站仍提供开发集接入验证或开发 smoke，可先按当前开发包验证；正式 smoke/full 请求使用正式包图片，必须等正式图片包切换后再提交。开发包不能读取正式题目中的图片标识。

把命令输出、网站连通性结果或错误文本反馈给我即可。收到反馈后再处理是否需要重新建立隧道，以及切换到 `/media/lxb/StarVision-deploy/datasets/rsu-formal800-v3`；不要反馈 API Key。

## 已确认旧域名单独解析失败：只重建 Quick Tunnel

2026-10-13 用户反馈：本机健康接口为 `ready`，仍使用 `rsu-dev100-v2`；`pypi.org` 和 `www.cloudflare.com` 解析成功，旧 Endpoint 解析失败；没有设置代理。该结果将问题范围缩小到旧域名或隧道相关路径，不能仅凭进程 `active` 判断公网已恢复，也不能据此断言校园 DNS 对全部 `trycloudflare.com` 域名都正常。

下一步仅重启 `starvision-quick-tunnel.service`，使其创建新 Quick Tunnel，然后检查新网址。新主机名将变化，网站需要填写新地址。图片包继续保持已确认的 `/media/lxb/StarVision-deploy/datasets/dev100-images`，API Key 沿用原值。不要重复执行重建命令；若新地址仍无法解析，保留输出后继续诊断。

在 4090 Linux SSH 终端完整运行：

```bash
bash <<'BASH'
set -euo pipefail
sv_python=/media/lxb/miniconda3/envs/starvision-eval/bin/python
sv_tunnel_unit=starvision-quick-tunnel.service
sv_model_pid=$(systemctl show starvision-eval.service -p MainPID --value)
if ! systemctl is-active --quiet starvision-eval.service || [ "$sv_model_pid" = 0 ]; then
  echo '模型服务未运行，请反馈状态，先不要重建隧道'
  exit 1
fi

sudo systemctl restart "$sv_tunnel_unit"

sv_endpoint=''
for sv_attempt in {1..30}; do
  sv_tunnel_pid=$(systemctl show "$sv_tunnel_unit" -p MainPID --value)
  if [ "$sv_tunnel_pid" != 0 ]; then
    sv_endpoint=$(
      sudo journalctl -u "$sv_tunnel_unit" -b "_PID=$sv_tunnel_pid" --no-pager -o cat |
      "$sv_python" -B -c 'import re,sys; urls=re.findall(r"https://[a-z0-9-]+\.trycloudflare\.com",sys.stdin.read()); print(urls[-1] if urls else "")'
    )
    if [ -n "$sv_endpoint" ]; then
      break
    fi
  fi
  sleep 2
done

if [ -z "$sv_endpoint" ]; then
  systemctl --no-pager show "$sv_tunnel_unit" \
    -p ActiveState -p SubState -p MainPID -p NRestarts
  echo '未取得新 Endpoint，请反馈输出，不要反复重启'
  exit 1
fi
if [ "$(systemctl show starvision-eval.service -p MainPID --value)" != "$sv_model_pid" ]; then
  echo '模型进程发生变化，请反馈输出，先不要提交网站测试'
  exit 1
fi
printf '\n新 Endpoint：%s\n\n' "$sv_endpoint"
echo 'MODEL_API_PROCESS_UNCHANGED'
sleep 3

cd /media/lxb/StarVision-deploy/StarVision
(
  set -a
  . /home/lxb/.config/starvision-eval/service.env
  set +a
  "$sv_python" -B -m competition_api check \
    --origin "$sv_endpoint" \
    --package /media/lxb/StarVision-deploy/datasets/dev100-images
)
echo 'NEW_ENDPOINT_CHECK_PASSED'
BASH
```

出现 `NEW_ENDPOINT_CHECK_PASSED` 后再在网站填写新 Endpoint 根地址和原 API Key。这个检查只发送一个合成问题，不消耗网站测评次数。当前仍是开发图片包，正式 smoke/full 必须等正式包切换后再提交。此处提供的是用户手动执行的恢复命令；是否恢复，以 4090 的实际输出及网站验证为准。
