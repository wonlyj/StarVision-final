# 视觉定位模块详细设计
## 功能与接口

模块接收遥感影像和目标指代表达，输出目标的水平边界框、置信度和带框可视化图。指代表达可以描述类别、颜色、相对位置或邻接关系；无匹配目标时返回结构化空结果。

## 数据与模型

训练数据将图像、文本表达和边界框统一为固定坐标约定。裁剪、缩放、翻转和旋转必须同步更新边界框；越界框经过裁剪，面积退化的框被过滤。模型使用共享视觉特征和文本条件定位头，通过跨模态注意力融合目标语义与空间特征。

## 训练与搜索

```bash
python -m modules.visual_grounding.scripts.prepare_data --config modules/visual_grounding/configs/training.yaml
python -m modules.visual_grounding.scripts.train --config modules/visual_grounding/configs/training.yaml
```

搜索比较 L1 框回归、广义 IoU 和排序约束的权重组合，学习率为 1e-4 或 5e-5，并比较随机种子 17、42、3407。训练采用早停并保留若干最佳模型；选择时先比较验证集 Acc@0.5，再比较 Acc@0.7 和平均 IoU。

## 评测

```bash
python -m modules.visual_grounding.scripts.evaluate --config modules/visual_grounding/configs/default.yaml
```

评测输出逐样本预测框、真实框、IoU、Acc@0.5、Acc@0.7 和平均 IoU。所有指标使用同一边界框坐标定义和同一无目标处理规则。

## 权重

权重恢复到 `modules/visual_grounding/weights/`。
## 实现文件索引

- 模块实现：`modules/visual_grounding/src/`
- 训练与评测入口：`modules/visual_grounding/scripts/`
- 模块配置：`modules/visual_grounding/configs/`
- 单元测试：`modules/visual_grounding/tests/`
- 输入输出约束：[结构化接口说明](../schemas/visual-grounding.md)
