# 洪涝灾损变化描述扩展详细设计
## 功能定位

该模块是 StarVision 变化描述能力在灾害应急场景中的专项扩展。输入为同一区域的灾前、灾后遥感影像，输出建筑受洪涝影响的自然语言描述，并附带结构化灾损证据。模块训练与评测代码独立保留，但不改变八模块可视化系统的路由和部署边界。

## 算法结构

模块复用 Qwen2-VL 的双时相视觉编码、固定聊天模板与注意力层 LoRA，同时增加 `FloodTemporalAdapter`、`FloodEvidenceHead` 和水相关门控。证据头学习水体范围、建筑区域、受影响区域及变化强度等结构化信号；门控结果作为生成约束，帮助模型区分建筑新增/拆除与灾后损坏，并降低阴影、云层、季节差异和配准偏差引起的误描述。

## 数据构造

RSCC/EBD 与 xBD 样本经过路径解析、时相配对、文本清洗、结构化证据抽取、近重复检查和固定划分后写入 JSONL 清单。可用样本共 4579 个：训练 3642、验证 457、测试 480；测试集包含 EBD 388 个与 xBD 92 个样本。原始数据不随项目分发，目录与清单由 `scripts/prepare_data.py` 生成。

## 训练与搜索

```bash
python modules/flood_change_captioning/scripts/prepare_data.py --config modules/flood_change_captioning/configs/training.yaml
python modules/flood_change_captioning/scripts/prepare_features.py --config modules/flood_change_captioning/configs/training.yaml
python modules/flood_change_captioning/scripts/train.py --config modules/flood_change_captioning/configs/training.yaml
python modules/flood_change_captioning/scripts/select_candidate.py --config modules/flood_change_captioning/configs/training.yaml
```

搜索先比较证据头隐藏维度 128/192/256，再比较学习率 1e-4、2e-4、5e-5，最后比较随机种子 17、42、73。采用配置为隐藏维度 128、学习率 5e-5、随机种子 17、训练 3 轮；生成适配器采用 LoRA 秩 32、缩放系数 64、学习率 1e-4、训练 3 轮，仅注入注意力投影层。

## 冻结测试

```bash
python modules/flood_change_captioning/scripts/generate_test_predictions.py --config modules/flood_change_captioning/configs/eval.yaml
python modules/flood_change_captioning/scripts/evaluate.py --config modules/flood_change_captioning/configs/eval.yaml
```

480 对冻结测试样本的整体指标为：BLEU-1 0.182152、BLEU-2 0.069519、METEOR 0.234598、ROUGE-L 0.135710、CIDEr-D 0.056863。逐样本预测、引用答案、分来源指标和搜索摘要位于 `evaluation/results/flood_change_captioning/`。

## 模型文件

模型文件通过独立模型包恢复到 `modules/flood_change_captioning/weights/`。所需文件和相对路径见该目录中的 `README.md`。
## 实现文件索引

- 模块实现：`modules/flood_change_captioning/src/`
- 训练与评测入口：`modules/flood_change_captioning/scripts/`
- 模块配置：`modules/flood_change_captioning/configs/`
- 单元测试：`modules/flood_change_captioning/tests/`
- 输入输出约束：[结构化接口说明](../schemas/flood-change-captioning.md)
