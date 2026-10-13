# 目标计数模块详细设计
## 功能与接口

模块接收遥感影像、目标类别和可选提示，输出目标数量、检测框、置信度及计数可视化。检测结果与最终计数来自同一组候选框，保证结构化数量与图像证据一致。

## 模型结构

学生模型使用多尺度特征提取、类别条件检测头与计数聚合。训练时可引入 LAE-DINO 教师模型导出的框、类别和置信度作为软目标；教师仅用于离线知识蒸馏，部署时只加载轻量学生模型。推理后处理包括置信度阈值、非极大值抑制、类别过滤和数量汇总。

## 数据准备与训练

```bash
python -m modules.object_counting.scripts.prepare_data --config modules/object_counting/configs/training.yaml
python -m modules.object_counting.scripts.train --config modules/object_counting/configs/training.yaml
```

训练搜索先比较学生模型宽度、Smooth L1/Poisson 计数损失、批量大小和学习率，再比较蒸馏权重 0.1/0.3/0.5，最后比较随机种子 17/42/73。验证集选择规则优先最小化 MAE，其次比较精确计数率、RMSE 与检测框质量。

## 教师导出与评测

教师模型导出方法见 `LAE_DINO_EXPORTER.md`。正式计数评测运行：

```bash
python -m modules.object_counting.scripts.evaluate --config modules/object_counting/configs/default.yaml
```

评测输出 MAE、RMSE、精确计数率、逐样本预测数量和检测框。MME-Real-RS 等压力测试使用独立入口和协议，不与公开数据集全量成绩混合汇总。

## 权重

学生模型权重恢复到 `modules/object_counting/weights/`；教师模型可放置在外部教师模型目录，通过配置显式引用。
## 实现文件索引

- 模块实现：`modules/object_counting/src/`
- 训练与评测入口：`modules/object_counting/scripts/`
- 模块配置：`modules/object_counting/configs/`
- 单元测试：`modules/object_counting/tests/`
- 输入输出约束：[结构化接口说明](../schemas/object-counting.md)
