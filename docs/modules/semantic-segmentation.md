# 语义分割模块详细设计
## 功能与接口

模块对高分辨率遥感影像执行像素级地物分类，输出类别掩膜、面积统计和颜色叠加图。Potsdam 标签映射保持固定，忽略标签不参与损失和指标聚合。

## 数据构造

原始大幅影像按重叠窗口切片，影像与标签使用相同坐标；训练切片可执行同步增强，验证和测试按照完整瓦片的地理身份划分，防止相邻重叠切片跨集合泄漏。推理时使用滑窗覆盖整幅影像，并在重叠区域对 logits 进行融合。

## 模型与训练

模型采用 MiT-B0 多尺度 Transformer 编码器和轻量分割解码头。训练目标由像素交叉熵和 Dice 损失组成。

```bash
python -m modules.semantic_segmentation.scripts.prepare_data --config modules/semantic_segmentation/configs/training.yaml
python -m modules.semantic_segmentation.scripts.train --config modules/semantic_segmentation/configs/training.yaml
```

训练使用 AdamW、512 像素裁剪、批量大小 8 和 50 个轮次；搜索学习率 1e-4/2e-4、Dice 权重 0.5/1.0 与随机种子 17/42/73。模型选择以完整瓦片 mIoU 为主。

## 评测

```bash
python -m modules.semantic_segmentation.scripts.evaluate --config modules/semantic_segmentation/configs/default.yaml
```

评测输出 mIoU、像素准确率、类别级 IoU、混淆矩阵和逐瓦片预测掩膜。完整瓦片指标用于报告，切片指标仅用于训练诊断。

## 权重

权重恢复到 `modules/semantic_segmentation/weights/`。
## 实现文件索引

- 模块实现：`modules/semantic_segmentation/src/`
- 训练与评测入口：`modules/semantic_segmentation/scripts/`
- 模块配置：`modules/semantic_segmentation/configs/`
- 单元测试：`modules/semantic_segmentation/tests/`
- 输入输出约束：[结构化接口说明](../schemas/semantic-segmentation.md)
