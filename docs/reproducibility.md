# Linux 4090 复现流程

1. 将六个完整数据集目录放到项目根 `datasets/` 下，目录名与 `datasets/README.md` 一致。
2. 创建 Python 3.11 环境，先安装匹配驱动的 CUDA PyTorch，再执行 `python -m pip install -r requirements.txt` 和 `python -m pip check`。
3. 执行 `python scripts/preflight_release.py --strict --xlrs-complete`，核验依赖、完整数据目录、权重和 CUDA。
4. 为每个任务生成标准 manifest；格式见 `evaluation/README.md`。先用少量样本完成真实权重 smoke，再去掉限制跑全量。
5. 先生成 `PACKAGE_MANIFEST.json` 与声明元数据，再使用 `python -m evaluation.tasks.<task> --generate ... --claim-metadata ...`。保留 manifest、predictions、result JSON 与终端日志。
6. 运行 `evaluation/artifact_inventory.py` 和三个 MLLM 的 `evaluation/benchmark_mllm.py`。
7. 将结果复制到新的只读归档目录，生成 SHA256；不要覆盖失败或未选择候选。

正式评测无需启动前后端。前后端只用于系统可视化展示与独立端到端验收。
