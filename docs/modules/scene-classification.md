# 场景分类模块详细设计
## 功能与接口

模块将单幅遥感影像映射为场景类别，输出类别名称、置信度及可选的类别概率分布。模型用于识别机场、港口、住宅区、农田、森林等整体场景，不承担像素级分割。

## 模型与训练

模型采用 MiT-B0 多尺度 Transformer 主干和任务专用分类头。图像按固定尺度归一化，训练阶段使用受控随机裁剪、翻转和颜色扰动，验证与测试使用确定性变换。

```bash
python -m modules.scene_classification.scripts.prepare_data --config modules/scene_classification/configs/training.yaml
python -m modules.scene_classification.scripts.train --config modules/scene_classification/configs/training.yaml
```

训练使用 AdamW、权重衰减 0.01、批量大小 64 和 30 个轮次；搜索学习率 1e-4、3e-4、5e-4 及随机种子 17/42/73。验证集总体准确率决定模型选择，类别级召回率和宏平均 F1 用于检查类别不均衡。

## 评测

```bash
python -m modules.scene_classification.scripts.evaluate --config modules/scene_classification/configs/default.yaml
```

NWPU-RESISC45 评测保持训练、验证、测试划分固定，输出总体准确率、宏平均 F1、混淆矩阵和逐类别指标。

## 权重

权重恢复到 `modules/scene_classification/weights/`。
## 实现文件索引

- 模块实现：`modules/scene_classification/src/`
- 训练与评测入口：`modules/scene_classification/scripts/`
- 模块配置：`modules/scene_classification/configs/`
- 单元测试：`modules/scene_classification/tests/`
- 输入输出约束：[结构化接口说明](../schemas/scene-classification.md)
