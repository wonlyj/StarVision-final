# 自包含全量评测套件

`evaluation/` 提供与系统模块解耦的评测入口。八个系统任务入口仅调用对应模块与本目录的确定性指标实现；洪涝灾损变化描述使用扩展模块自带的冻结测试入口。

## 标准 manifest

每行是一个 JSON 对象，至少包含唯一 `id`、传给模块的 `inputs`，以及本任务真值。例如：

```json
{"id":"sample-1","inputs":{"image":"datasets/NWPU-RESISC45/...jpg","top_k":1},"label_index":0,"class_names":["airplane","airport"]}
```

不同任务真值字段：变化检测/语义分割为 `mask`；两类描述为 `references`；定位为 `bbox`；问答为 `answer` 与 `question_type`；计数为 `count`；分类为 `label_index` 与完整 `class_names`。所有相对路径均相对项目根目录解析，因此在 Linux 4090 上仍统一使用 `datasets/...`。Potsdam 支持单通道类别索引图和官方 RGB 标签色；可额外提供 `official_eroded_mask`，没有时只会生成明确标记的本地侵蚀近似口径，且不允许声明为严格 ISPRS 官方口径。

已有模块准备好的 JSONL 可转换为统一格式：

```bash
python -m evaluation.prepare_manifest visual_qa \
  --source <模块准备的测试JSONL> \
  --data-prefix datasets/VRSBench \
  --output evaluation/manifests/visual_qa.test.jsonl
```

转换器只做字段和便携路径归一化，不重新划分数据，也不接受历史评测结果作为真值。正式运行前应人工抽查至少 20 条并记录 manifest SHA256。

> 重要：当前发布的 `change_detection` 权重和输出是背景/变化二分类。评测器将 LEVIR-MCI 的道路和建筑标签合并为“变化”，输出二分类 mIoU、Pixel Accuracy、逐类 IoU/Precision/Recall/F1 与混淆矩阵。结果会标记 `protocol_id=starvision_binary_change_v1`、`official_protocol_match=false`；可作为明确披露口径的技术报告结果，但不得改名为 LEVIR-MCI 原论文三分类成绩。

## 单任务命令

```bash
python -m evaluation.tasks.scene_classification \
  --manifest evaluation/manifests/scene_classification.test.jsonl \
  --predictions evaluation/results/scene_classification/predictions.jsonl \
  --output evaluation/results/scene_classification/result.json \
  --generate --device cuda:0 --precision bf16 --warmup 1 \
  --claim-metadata evaluation/results/scene_classification/claim.json
```

将模块名替换为：`change_detection`、`change_captioning`、`image_captioning`、`visual_grounding`、`visual_qa`、`object_counting`、`scene_classification`、`semantic_segmentation`。正式结果不要使用 `--allow-partial`。

如果已有预测，只去掉 `--generate`；这样可以复核指标而不重新跑模型。`--config` 接受 JSON 覆盖模块配置。八个任务专用入口不会接受额外的位置参数，因此不能被命令行误换成另一个任务。

正式运行前先冻结发布清单，再生成声明元数据：

```bash
python scripts/build_package_manifest.py
python -m evaluation.build_claim_metadata scene_classification \
  --manifest evaluation/manifests/scene_classification.test.jsonl \
  --split official-test-v1 --full-test-set --data-complete \
  --output evaluation/results/scene_classification/claim.json
```

两个布尔声明必须在人工核对完整测试集后显式提供。元数据同时记录 manifest、指标协议、权重清单和发布包身份；缺少它时结果只作诊断。`report_claim_eligible` 表示当前披露协议可进入报告，`official_claim_eligible` 还要求与数据集论文协议一致，因此当前二分类变化检测即使完整也保持为 `false`。

## 证据工具

```bash
python -m evaluation.artifact_inventory --output evaluation/results/artifact-inventory.json
python -m evaluation.benchmark_mllm image_captioning --manifest <manifest> --output <json> --precision bf16 --warmup-samples 3 --max-samples 30
python -m evaluation.aggregate_runs <10个scene结果JSON> --metric overall_accuracy --expected-runs 10 --output <json>
python -m evaluation.benchmarks mme-real-rs --references <ref.jsonl> --predictions <pred.jsonl> --generate --claim-metadata <claim.json> --output <json>
python -m evaluation.xlrs_vqa prepare-vqa --dataset-root <XLRS_ROOT>/XLRS-Bench-lite --output evaluation/manifests/xlrs-bench-lite.vqa.jsonl
python -m evaluation.xlrs_vqa run-vqa --dataset-root <XLRS_ROOT>/XLRS-Bench-lite --references evaluation/manifests/xlrs-bench-lite.vqa.jsonl --predictions evaluation/results/xlrs-bench-lite/predictions.jsonl --output evaluation/results/xlrs-bench-lite/result.json --device cuda:0 --precision bf16
```

Linux 4090正式微基准建议依次执行：

```bash
mkdir -p evaluation/results/efficiency evaluation/logs

python -B -m evaluation.benchmark_mllm change_captioning \
  --manifest evaluation/manifests/change_captioning.test.jsonl \
  --output evaluation/results/efficiency/change-captioning.json \
  --device cuda:0 --precision bf16 --warmup-samples 3 --max-samples 30 --sample-seed 3407 \
  2>&1 | tee evaluation/logs/efficiency-change-captioning.log

python -B -m evaluation.benchmark_mllm image_captioning \
  --manifest evaluation/manifests/image_captioning.test.jsonl \
  --output evaluation/results/efficiency/image-captioning.json \
  --device cuda:0 --precision bf16 --warmup-samples 3 --max-samples 30 --sample-seed 3407 \
  2>&1 | tee evaluation/logs/efficiency-image-captioning.log

python -B -m evaluation.benchmark_mllm visual_qa \
  --manifest evaluation/manifests/visual_qa.test.jsonl \
  --output evaluation/results/efficiency/visual-qa.json \
  --device cuda:0 --precision bf16 --warmup-samples 3 --max-samples 100 --sample-seed 3407 \
  2>&1 | tee evaluation/logs/efficiency-visual-qa.log
```

`benchmark_mllm` 使用流式生成测 TTFT；不要把常规 `module_inference_time_ms` 当作TTFT。工具单独记录1个冷启动样本，再执行 `--warmup-samples` 个不计入统计的预热样本；正式平均值/P95至少使用30个计量样本。变化描述和图像描述建议 `--max-samples 30`，VQA建议100。计量样本从剩余清单中按 `--sample-seed` 固定抽取，种子和样本ID写入结果。每条样本证据保存便携输入、完整Prompt、原始输出、输入/输出Token和时间。

主TTFT从样本开始预处理计时，在第一个生成Token进入streamer时停止；`generation_ttft`则从 `model.generate()` 开始，二者都不等待完整单词解码。技术报告使用主TTFT，并可把纯生成TTFT放入附录。解码速度只统计首Token之后的Token，并用“总解码Token数/总解码秒数”聚合；若所有样本仅输出1个Token，结果自动标记 `decode_throughput_applicable=false`，技术报告的Token/s填写 `N/A（单Token输出不适用）`。至少3个生成案例应从完整评测或独立案例运行中选取，不能用3个案例替代30个以上性能样本。

资源结果同时提供：`peak_process_gpu_used_bytes`（NVML当前进程，报告主值）、`peak_torch_allocated_bytes`/`peak_torch_reserved_bytes`（仅PyTorch分配器）和 `peak_device_used_bytes`（整卡，含其他进程）。若NVML进程级值不可用，报告必须注明PyTorch reserved仅是下界；正式测量期间仍应保持GPU独占并归档 `nvidia-smi` 快照。

XLRS-Bench 的16个L3子任务不是同一种指标：公开Lite版包含13个VQA子任务，以逐任务Accuracy和13任务宏平均为主；另有2个视觉定位子任务，以Acc@0.5等定位指标评测；详细图像描述单独使用描述生成指标。三条结果不得强行合成一个Accuracy。当前移动硬盘等外部数据根目录通过 `--dataset-root` 显式传入，不写死Windows盘符或Linux挂载点；详见 `evaluation/XLRS-BENCH.md`。

八模块串行执行可复制 `evaluation/evaluation-plan.example.json` 后运行：

```bash
python -m evaluation.run_all --plan evaluation/evaluation-plan.json --summary evaluation/results/run-all-summary.json
```

计划必须为每个任务指定声明元数据；单个模块失败不会跳过其余昂贵任务，但最终进程仍返回失败并在汇总中保留各任务返回码。

## 结果归档

一次正式运行至少归档：manifest、predictions JSONL、mask sidecars、result JSON、终端日志、artifact inventory、环境快照和实际命令。基线、优化后和消融必须在同硬件、同 manifest、同指标协议下分别运行。
