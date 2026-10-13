# StarVision：正式图片包下载、校验与解压

适用电脑：当前 Windows 主机；使用 Windows PowerShell 5.1 或 PowerShell 7。更新日期：2026-10-12，公开下载版。

按第 1～5 节顺序运行，每次完整复制一个代码块。出现红色报错或 `FAILED` 就停止，不要接着运行下一节。这里下载的是正式测试的图片包，题目由测评平台通过 API 请求发送。

## 运行前准备

1. [正式图片包仓库](https://www.modelscope.cn/datasets/masonJ/rsu-formal800-v3-images)现已公开。2026-10-12 已匿名核对仓库文件列表和官方 SHA-256 文件，均返回 HTTP 200。现在无需事先申请访问授权，也无需获取或输入 SDK Token。
2. 本指南通过 SDK 按文件下载，直接取得 ZIP 和官方 `.sha256` 文件，不需要安装 Git LFS。仓库首页的 `MsDataset.load(...)` 是通用数据集加载示例；当前 StarVision 部署需要的是完整图片包及其清单。
3. 本地 `D:\anaconda3\envs\starvision` 已安装 ModelScope 1.37.1，本指南使用该版本已核对的下载接口，无需安装或升级软件。

ZIP 的官方文件大小为 **11,697,000,386 字节，约 11.70 GB / 10.89 GiB**。解压还需要额外空间，第 4 节会根据 ZIP 记录的未压缩大小检查剩余空间。

文件将保存到：

```text
D:\Datasets\rsu-formal800-v3\
├─ downloads\
│  ├─ rsu-formal800-v3-images.zip
│  └─ rsu-formal800-v3-images.zip.sha256
├─ unpacked\                 # 保留压缩包内原有目录结构
├─ zip-sha256-verified.txt    # 第 3 节通过后生成
├─ package-path.txt          # 第 4 节记录实际图片包目录
├─ validation-result.json    # 第 5 节通过后生成
└─ READY.txt                 # 第 5 节通过后生成
```

`unpacked` 下是否还有一层目录取决于主办方压缩包的实际结构。命令会自动寻找同时包含 `manifest.json` 和 `assets/` 的图片包目录，不要求你猜目录名称。

## 1. 检查现有环境及目标磁盘

在 Windows PowerShell 中运行：

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $svPython = 'D:\anaconda3\envs\starvision\python.exe'
    if (-not (Test-Path -LiteralPath $svPython -PathType Leaf)) {
        throw '找不到 StarVision Python，请停止并反馈此错误'
    }
    if (-not (Test-Path -LiteralPath 'D:\Datasets' -PathType Container)) {
        New-Item -ItemType Directory -Path 'D:\Datasets' | Out-Null
    }
    $svCheckCode = @'
import importlib.metadata
import inspect
from modelscope.hub.file_download import dataset_file_download
print('ModelScope:', importlib.metadata.version('modelscope'))
assert {'dataset_id', 'file_path', 'local_dir'} <= set(inspect.signature(dataset_file_download).parameters)
print('DOWNLOAD_API_CHECK_OK')
'@
    & $svPython -B -c $svCheckCode
    if ($LASTEXITCODE -ne 0) { throw '下载环境检查失败，请停止；不要自行升级模型环境' }
    Get-PSDrive -Name D | Select-Object Name, @{Name='Free_GiB';Expression={[math]::Round($_.Free / 1GB, 2)}}
}
```

成功标志：`DOWNLOAD_API_CHECK_OK`。解压前还会根据 ZIP 中记录的未压缩大小自动检查磁盘剩余空间。

## 2. 公开下载 ZIP 与官方校验文件

完整复制下面代码块即可开始下载，不会提示输入 SDK Token，也不需要 `MODEL_API_KEY`。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $svPython = 'D:\anaconda3\envs\starvision\python.exe'
    $svDownloadCode = @'
import sys
from pathlib import Path
from modelscope.hub.file_download import dataset_file_download

repo = 'masonJ/rsu-formal800-v3-images'
destination = Path('D:/Datasets/rsu-formal800-v3/downloads')
destination.mkdir(parents=True, exist_ok=True)
try:
    for filename in (
        'rsu-formal800-v3-images.zip.sha256',
        'rsu-formal800-v3-images.zip',
    ):
        downloaded = dataset_file_download(
            dataset_id=repo,
            file_path=filename,
            local_dir=str(destination),
        )
        expected_path = destination / filename
        if not downloaded or not expected_path.is_file() or expected_path.stat().st_size == 0:
            raise RuntimeError('downloaded file is missing or empty: ' + filename)
        print('DOWNLOAD_OK: ' + str(expected_path))
except Exception as exc:
    print('DOWNLOAD_FAILED: ' + type(exc).__name__ + '; check repository availability and network', file=sys.stderr)
    sys.exit(1)
'@
    & $svPython -B -c $svDownloadCode
    if ($LASTEXITCODE -ne 0) { throw '下载失败，请停止，先检查仓库文件列表和网络；当前公开下载无需 Token' }
}
```

应看到两个 `DOWNLOAD_OK`。下载中断后可以重新运行本节；SDK 会检查已有缓存，是否续传取决于当前下载状态，最终仍必须重新完成第 3 节校验。

如果返回 `401`、`403`、仓库或文件不存在错误，请先打开仓库的“数据集文件”页面核对两个文件是否仍公开，以及当前网络是否能访问 ModelScope。不要把 StarVision 的模型 API Key 当作下载凭证，也不要换成其他图片包继续执行。

## 3. 校验整个 ZIP 的 SHA-256

下面命令支持校验文件中的纯 SHA-256，以及常见的 `SHA-256  文件名` 格式。以重新下载的官方 `.sha256` 文件为准。

2026-10-12 匿名读取到的官方 ZIP SHA-256 为以下值，供核对参考；命令仍读取你下载的校验文件：

```text
01df79c16cc19f08e847b549417cb7ee4c1f3437d11c6c2af04f92caa5151fbd
```

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $svBase = 'D:\Datasets\rsu-formal800-v3'
    $svZipName = 'rsu-formal800-v3-images.zip'
    $svZip = Join-Path $svBase ('downloads\' + $svZipName)
    $svShaFile = $svZip + '.sha256'
    if (-not (Test-Path -LiteralPath $svZip -PathType Leaf)) { throw 'ZIP 不存在，请先完成下载' }
    if (-not (Test-Path -LiteralPath $svShaFile -PathType Leaf)) { throw '官方 SHA-256 文件不存在，请停止' }
    $svShaText = [System.IO.File]::ReadAllText($svShaFile).Trim([char]0xFEFF)
    $svExpectedHashes = @()
    foreach ($svLine in ($svShaText -split '\r?\n')) {
        if ($svLine -match '^\s*([0-9a-fA-F]{64})(?:[ \t]+\*?(.+?))?[ \t]*$') {
            $svHash = $Matches[1].ToLowerInvariant()
            $svListedName = $Matches[2]
            if ([string]::IsNullOrWhiteSpace($svListedName)) {
                $svExpectedHashes += $svHash
            } elseif (($svListedName.Trim() -replace '^\./', '') -eq $svZipName) {
                $svExpectedHashes += $svHash
            }
        }
    }
    if ($svExpectedHashes.Count -ne 1) {
        throw '官方校验文件无法唯一识别目标 ZIP 的 SHA-256，请停止并反馈校验文件格式'
    }
    $svActualHash = (Get-FileHash -LiteralPath $svZip -Algorithm SHA256).Hash.ToLowerInvariant()
    Write-Output ('官方 SHA-256：' + $svExpectedHashes[0])
    Write-Output ('本地 SHA-256：' + $svActualHash)
    if ($svActualHash -ne $svExpectedHashes[0]) {
        throw 'ZIP_SHA256_FAILED：压缩包与官方校验值不一致，不要解压或部署'
    }
    [System.IO.File]::WriteAllText(
        (Join-Path $svBase 'zip-sha256-verified.txt'),
        $svActualHash + [Environment]::NewLine,
        (New-Object System.Text.UTF8Encoding($false))
    )
    Write-Output 'ZIP_SHA256_OK'
}
```

只有出现 `ZIP_SHA256_OK` 才继续。哈希不一致时保留错误输出，先重新下载并再校验，不能用修改 `.sha256` 文件的方式通过校验。

## 4. 解压并识别正式图片包目录

本节会再次确认 ZIP 与第 3 节已校验的文件一致，检查空间，再解压。不会覆盖已有的 `unpacked` 目录。如果之前已经成功解压，直接运行第 5 节；如果上次解压中途失败，先保留现场并反馈错误，不要覆盖混用。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $svPython = 'D:\anaconda3\envs\starvision\python.exe'
    $svBase = 'D:\Datasets\rsu-formal800-v3'
    $svZip = Join-Path $svBase 'downloads\rsu-formal800-v3-images.zip'
    $svReceipt = Join-Path $svBase 'zip-sha256-verified.txt'
    if (-not (Test-Path -LiteralPath $svReceipt -PathType Leaf)) { throw '请先完成第 3 节 ZIP 校验' }
    $svRecordedHash = [System.IO.File]::ReadAllText($svReceipt).Trim()
    $svCurrentHash = (Get-FileHash -LiteralPath $svZip -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($svRecordedHash -notmatch '^[0-9a-f]{64}$' -or $svCurrentHash -ne $svRecordedHash) {
        throw 'ZIP 已改变或校验记录无效，请重新运行第 3 节'
    }
    $svExtractCode = @'
import json
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath

base = Path('D:/Datasets/rsu-formal800-v3')
archive = base / 'downloads/rsu-formal800-v3-images.zip'
destination = base / 'unpacked'
if destination.exists() or destination.is_symlink():
    raise SystemExit('EXTRACT_STOPPED: unpacked already exists; no files were overwritten')
with zipfile.ZipFile(archive) as zf:
    entries = zf.infolist()
    if not entries:
        raise SystemExit('EXTRACT_FAILED: empty ZIP')
    names = set()
    for entry in entries:
        name = entry.filename.replace(chr(92), '/')
        path = PurePosixPath(name)
        if (path.is_absolute() or not path.parts or
            any(p in ('.', '..') or ':' in p or p.endswith((' ', '.')) for p in path.parts) or
            stat.S_ISLNK(entry.external_attr >> 16)):
            raise SystemExit('EXTRACT_FAILED: unsupported ZIP entry: ' + name)
        key = str(path).casefold()
        if key in names:
            raise SystemExit('EXTRACT_FAILED: duplicate ZIP path: ' + name)
        names.add(key)
    required = sum(entry.file_size for entry in entries) + 512 * 1024 * 1024
    free = shutil.disk_usage(base).free
    print('UNPACKED_SIZE_GiB: ' + str(round((required - 512 * 1024 * 1024) / 1024**3, 3)))
    print('FREE_SPACE_GiB: ' + str(round(free / 1024**3, 3)))
    if free < required:
        raise SystemExit('EXTRACT_FAILED: insufficient disk space')
    destination.mkdir()
    for entry in entries:
        relative = PurePosixPath(entry.filename.replace(chr(92), '/'))
        target = destination.joinpath(*relative.parts)
        if entry.is_dir() or entry.filename.endswith(chr(92)):
            target.mkdir(parents=True, exist_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(entry) as source, target.open('xb') as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)

candidates = [p.parent for p in destination.rglob('manifest.json') if (p.parent / 'assets').is_dir()]
if len(candidates) != 1:
    raise SystemExit('EXTRACT_FAILED: expected one manifest.json + assets package; found ' + str(len(candidates)))
package = candidates[0].resolve()
manifest = json.loads((package / 'manifest.json').read_text(encoding='utf-8'))
if manifest.get('dataset_id') != 'rsu-formal800-v3':
    raise SystemExit('EXTRACT_FAILED: dataset_id is not rsu-formal800-v3')
if manifest.get('format') != 'rsu-sealed-images-v1':
    raise SystemExit('EXTRACT_FAILED: unexpected manifest format')
(base / 'package-path.txt').write_text(str(package) + '\n', encoding='utf-8')
print('EXTRACT_OK')
print('DATASET_ID_OK: rsu-formal800-v3')
print('FORMAL_PACKAGE_PATH: ' + str(package))
'@
    & $svPython -B -c $svExtractCode
    if ($LASTEXITCODE -ne 0) { throw '解压或正式包识别失败，请停止并保留错误输出' }
}
```

成功标志：`EXTRACT_OK`、`DATASET_ID_OK: rsu-formal800-v3`，以及实际的 `FORMAL_PACKAGE_PATH`。保留 `assets/` 下原始文件名和 `manifest.json`，不要给图片添加扩展名或重命名。

## 5. 使用 StarVision 校验每张图片的 SHA-256

这一节调用现有 `competition_api verify`，检查清单、文件大小及每个图片文件的 SHA-256；不加载模型，也不需要模型 API Key。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $svPython = 'D:\anaconda3\envs\starvision\python.exe'
    $svBase = 'D:\Datasets\rsu-formal800-v3'
    $svPathFile = Join-Path $svBase 'package-path.txt'
    if (-not (Test-Path -LiteralPath $svPathFile -PathType Leaf)) { throw '请先成功完成第 4 节' }
    $svPackage = [System.IO.File]::ReadAllText($svPathFile).Trim()
    $svAllowedRoot = [System.IO.Path]::GetFullPath((Join-Path $svBase 'unpacked'))
    $svFullPackage = [System.IO.Path]::GetFullPath($svPackage)
    if ($svFullPackage -ne $svAllowedRoot -and -not $svFullPackage.StartsWith($svAllowedRoot + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw '图片包路径不在预期的 unpacked 目录内，请停止'
    }
    Set-Location -LiteralPath 'D:\StarVision-完整项目'
    $svJsonLines = & $svPython -B -m competition_api verify --package $svFullPackage
    if ($LASTEXITCODE -ne 0) { throw '图片包逐文件校验失败，请停止，不要部署此图片包' }
    $svJson = $svJsonLines -join [Environment]::NewLine
    $svResult = $svJson | ConvertFrom-Json
    if ($svResult.verified -ne $true -or $svResult.dataset_id -ne 'rsu-formal800-v3') {
        throw '校验结果或 dataset_id 不符合正式图片包要求，请停止'
    }
    [System.IO.File]::WriteAllText((Join-Path $svBase 'validation-result.json'), $svJson + [Environment]::NewLine, (New-Object System.Text.UTF8Encoding($false)))
    [System.IO.File]::WriteAllText((Join-Path $svBase 'READY.txt'), 'rsu-formal800-v3 verified' + [Environment]::NewLine + $svFullPackage + [Environment]::NewLine, (New-Object System.Text.UTF8Encoding($false)))
    Write-Output $svJson
    Write-Output 'FORMAL_PACKAGE_READY'
    Write-Output ('实际图片包目录：' + $svFullPackage)
}
```

成功结果应包含：

```text
{"verified": true, "dataset_id": "rsu-formal800-v3", "asset_count": <实际图片文件数量>}
```

上面的 `asset_count` 是说明性占位，运行时会输出实际整数。800 是题目数量，图片数量不一定是 800，不能据此判断下载不完整。

最后出现 `FORMAL_PACKAGE_READY` 后，Windows 端下载、解压和全部图片校验完成。可以反馈终端最后的 JSON、实际图片包目录和 `ZIP_SHA256_OK`；不要发送任何账号凭证或模型 API Key。

## 接下来与 4090 部署的关系

Windows 下载完成后，还要将第 5 节显示的**实际图片包目录整个复制到 4090 Linux**，其中 `manifest.json` 和 `assets/` 必须一起复制，并在 Linux 再运行 `competition_api verify`。随后将模型 API 服务的 `--package` 指向正式图片包，检查 `/healthz` 的 `dataset_id` 为 `rsu-formal800-v3`。

只把 ZIP 放在 Windows 上，或只下载而不切换 Linux 服务的图片包路径，都不能完成正式接入。当前指南只执行 Windows 下载与文件校验，不启动正式 smoke/full，也不切换 Linux 服务。根据正式通知，需在首次正式 smoke/full 前完成部署准备及版本冻结。

## 依据与验证范围

- 图片包仓库、两个文件名及 `dataset_id` 来自桌面的《初赛正式客观分测试通知.pdf》。仓库已在 2026-10-12 公开，本文已通过不携带 Cookie 或授权头的请求核对文件列表及 94 字节的 SHA-256 文件，没有下载完整 ZIP，也没有使用你的账号凭证。
- [ModelScope 官方命令行下载说明](https://github.com/modelscope/modelscope/blob/master/docs/source/command.md)：支持数据集文件下载和指定本地目录。
- [ModelScope 官方下载接口源码](https://github.com/modelscope/modelscope/blob/master/modelscope/hub/file_download.py)：本文从 PowerShell 调用 Python SDK 的 `dataset_file_download`，指定仓库、文件名和 `local_dir`，不要求传入 Token。
- 已核对本地 ModelScope 1.37.1 的实际函数参数及 StarVision 的 `competition_api verify` 实现，并在隔离进程中禁用 Token 环境变量和凭证缓存，实际用该 SDK 成功下载了官方 94 字节校验文件。已在 Windows PowerShell 5.1 上用微型模拟包验证：环境检查、两种校验文件格式、带外层目录的解压、逐图片 SHA-256，以及哈希错误、ZIP 改变和已有解压目录时停止。完整图片包实际下载及校验结果，以你手动运行后的输出为准。
