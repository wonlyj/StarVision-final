# 图像描述模块详细设计
## 功能与接口

模块接收单幅遥感影像和可选指令，输出覆盖主要地物、属性与空间关系的自然语言描述。模块既可单独调用，也可作为复合任务中的语义摘要工具。

## 模型与训练

模型采用 Qwen2-VL-2B-Instruct 与 QLoRA。视觉编码器、重采样器和语言基座以低比特方式加载并保持冻结，训练只更新注意力层适配器；统一聊天模板将图像、任务指令和答案边界显式分开，损失仅作用于答案 token。数据清洗去除空描述、异常字符、明显截断与重复样本，同一影像的多参考文本固定在同一划分。

```bash
python -m modules.image_captioning.scripts.train --config modules/image_captioning/configs/training.yaml
```

超参数搜索比较 LoRA 秩 32/64、学习率 1e-4/2e-4 与随机种子 17/42/73。验证集 CIDEr 为主选择指标，BLEU、METEOR、ROUGE-L、平均长度和重复率用于检查描述质量与退化。

## 评测

```bash
python -m modules.image_captioning.scripts.evaluate --config modules/image_captioning/configs/default.yaml
```

评测输出逐样本原始文本、多参考答案和语料级指标。传统文本指标只衡量词汇与短语重合，解读结果时应结合地物正确性、空间关系和幻觉样本检查。

## 权重

基础模型恢复到 `models/Qwen2-VL-2B-Instruct/`，适配器恢复到 `modules/image_captioning/weights/`。
## 实现文件索引

- 模块实现：`modules/image_captioning/src/`
- 训练与评测入口：`modules/image_captioning/scripts/`
- 模块配置：`modules/image_captioning/configs/`
- 单元测试：`modules/image_captioning/tests/`
- 输入输出约束：[结构化接口说明](../schemas/image-captioning.md)
