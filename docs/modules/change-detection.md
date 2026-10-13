# 变化检测模块详细设计
## 功能与接口

模块接收同一区域、已经配准的两个时相遥感影像，输出背景/变化二值掩膜、变化面积比例、结构化统计与可视化产物。模块实现 `BaseModule` 统一接口，可由编排器独立调用；道路和建筑变化在本任务中统一归入“变化”类别。

## 模型结构

模型采用 TinyCD-Lite 双时相共享编码器。两个时相使用同一组编码权重提取多尺度特征，在各层计算绝对差异并进行跨时相交互，随后通过跳跃连接送入轻量解码器，恢复到原始影像分辨率并执行像素级二分类。共享编码能够减少参数量并约束两个时相位于同一特征空间，多尺度差异融合同时覆盖小目标边界和大区域变化。

## 数据处理

训练样本由 `image_t1`、`image_t2` 和像素掩膜构成。裁剪、缩放、翻转和旋转对两个时相及标签同步执行，保证空间对应关系不被破坏。数据审计检查路径、尺寸、标签值域、空掩膜比例和重复样本；训练、验证、测试按照固定清单读取。

## 训练与超参数搜索

```bash
python -m modules.change_detection.scripts.audit_data --config modules/change_detection/configs/training.yaml
python -m modules.change_detection.scripts.train --config modules/change_detection/configs/training.yaml
```

搜索比较交叉熵加 Dice 与 Focal 加 Dice 两类目标函数、变化类别权重、学习率及随机种子 17/42/73。模型选择优先比较验证集变化类 IoU，其次比较 mIoU、F1 与边界质量。训练保留最佳验证模型和最后一轮模型，但冻结测试仅使用选择规则确定的模型文件。

## 评测

```bash
python -m modules.change_detection.scripts.evaluate --config modules/change_detection/configs/default.yaml
```

评测输出混淆矩阵、像素准确率、变化类精确率/召回率/F1、变化类 IoU 与二分类 mIoU，并保存逐样本预测掩膜。结果口径不得与 LEVIR-MCI 原论文三分类指标混写。

## 权重

权重恢复到 `modules/change_detection/weights/`，具体文件见该目录 `README.md`。
## 实现文件索引

- 模块实现：`modules/change_detection/src/`
- 训练与评测入口：`modules/change_detection/scripts/`
- 模块配置：`modules/change_detection/configs/`
- 单元测试：`modules/change_detection/tests/`
- 输入输出约束：[结构化接口说明](../schemas/change-detection.md)
