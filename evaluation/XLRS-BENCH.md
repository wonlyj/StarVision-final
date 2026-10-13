# XLRS-Bench离线压力测评

## 正确的报告口径

XLRS-Bench共有16个L3子任务，但包含三种不同的视觉语言形式：

- 13个VQA子任务：公开数据为3,080条 `XLRS-Bench-lite`，正式主指标为逐L3任务Accuracy及13任务宏平均；同时给出按样本微平均和感知/推理分组。
- 2个视觉定位子任务：Fine-grained Visual Grounding与Condition-based Visual Grounding，单独报告定位指标。
- 1个详细图像描述子任务：Detailed Image Captioning，单独报告描述生成指标。

不得将上述异构指标相加或全部当成Accuracy。官方完整基准包含45,942条标注；公开的Lite VQA结果必须明确写成“XLRS-Bench-lite（3,080条）”。

## 数据路径

数据不要求复制到项目盘。评测命令始终通过 `XLRS_ROOT` 传入，不把任一机器的盘符、用户名或挂载点写入共享代码和提交文档。

## Linux准备

```bash
cd <STARVISION_ROOT>

export PYTHON_BIN='<STARVISION_PYTHON>'
export XLRS_ROOT='<XLRS_ROOT>'
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

test -f "$XLRS_ROOT/XLRS-Bench-lite/dataset_dict.json"
test -f "$XLRS_ROOT/XLRS-Bench-lite/train/state.json"

"$PYTHON_BIN" -m pip install -r requirements.txt
mkdir -p evaluation/manifests evaluation/results/xlrs-bench-lite evaluation/logs
```

## 生成13任务VQA真值清单

此步骤只在清单中记录数据行号、问题、选项、答案和子任务，不复制Arrow中的图像。

```bash
"$PYTHON_BIN" -B -m evaluation.xlrs_vqa prepare-vqa \
  --dataset-root "$XLRS_ROOT/XLRS-Bench-lite" \
  --split train \
  --output evaluation/manifests/xlrs-bench-lite.vqa.jsonl \
  2>&1 | tee evaluation/logs/xlrs-bench-lite-prepare.log

test "$(wc -l < evaluation/manifests/xlrs-bench-lite.vqa.jsonl)" -eq 3080
sha256sum evaluation/manifests/xlrs-bench-lite.vqa.jsonl \
  | tee evaluation/results/xlrs-bench-lite/manifest.sha256
```

## 单样本冒烟

```bash
"$PYTHON_BIN" -B -m evaluation.xlrs_vqa run-vqa \
  --dataset-root "$XLRS_ROOT/XLRS-Bench-lite" \
  --split train \
  --references evaluation/manifests/xlrs-bench-lite.vqa.jsonl \
  --predictions /tmp/xlrs-bench-lite.smoke.predictions.jsonl \
  --output /tmp/xlrs-bench-lite.smoke.result.json \
  --device cuda:0 \
  --precision bf16 \
  --warmup 0 \
  --max-samples 1 \
  2>&1 | tee evaluation/logs/xlrs-bench-lite-smoke.log
```

冒烟结果只验证Arrow解码、多图Prompt、本地基座、VQA adapter和CUDA链路，不能写入正式成绩。

## 3,080条全量评测

逐样本预测会立即追加到JSONL。若进程意外中断，使用同一命令增加 `--resume`，已有ID不会重复推理。

> 提示词协议身份必须为 `xlrs-bench-lite-choice-prompt-v2`。该版本支持OMS的二选一题，且会去除数据选项中已有的 `(A)` 至 `(D)` 标签，避免生成重复标签。旧版结果缺少此身份，不能与v2结果混合续跑；`--resume` 会自动丢弃身份不匹配的旧行并重新推理。

修复版第一次正式运行不要添加 `--resume`：输出文件以写入模式打开，会直接覆盖原目录中的旧 `predictions.jsonl` 和 `result.json`。只有本次修复版运行意外中断后，才在完全相同的命令上增加 `--resume`。

```bash
set -o pipefail

"$PYTHON_BIN" -B -m evaluation.xlrs_vqa run-vqa \
  --dataset-root "$XLRS_ROOT/XLRS-Bench-lite" \
  --split train \
  --references evaluation/manifests/xlrs-bench-lite.vqa.jsonl \
  --predictions evaluation/results/xlrs-bench-lite/predictions.jsonl \
  --output evaluation/results/xlrs-bench-lite/result.json \
  --device cuda:0 \
  --precision bf16 \
  --warmup 1 \
  2>&1 | tee evaluation/logs/xlrs-bench-lite.log

XLRS_STATUS=${PIPESTATUS[0]}
test "$XLRS_STATUS" -eq 0 || exit "$XLRS_STATUS"
```

断点续跑时只增加：

```bash
--resume
```

正式完成判据：`reference_count=prediction_count=evaluated_count=3080`、失败/缺失/意外均为0、观察到的子任务恰好为OC、RC、OLUC、RLUC、OCC、OCL、OMS、OSR、RP、AD、ECR、CCR、RCCD。
同时必须满足 `incompatible_prompt_count=0` 和 `report_claim_eligible=true`。`answer` 是归一化后的选项字母，`raw_answer` 是模型原始文字；原始文字不能唯一映射到某个选项时，`answer` 保持空字符串并按答错计分，严禁人工猜测补写。

## 当前尚不能宣称的内容

仅完成上述命令后，只能报告XLRS-Bench-lite的13任务VQA结果。视觉定位与详细图像描述必须使用各自公开数据和专用指标另行评测；缺少描述数据时，不得生成或宣称16任务完整结果。
