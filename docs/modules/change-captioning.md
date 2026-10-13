# 变化描述模块详细设计
## 功能与接口

模块接收前后两个时相的遥感影像和可选提示词，生成自然语言变化描述。输出保留原始文本、结构化任务标识和必要的可视化产物，适用于建筑、道路、地表覆盖等变化的语义解释。

## 模型结构

模块以 Qwen2-VL-2B-Instruct 为共享多模态基座。两个时相按固定顺序写入统一聊天模板，分别编码为视觉 token，并与任务提示共同送入语言解码器。基础模型保持冻结，只在注意力投影层注入 LoRA 低秩增量，从而以较小模型文件获得任务适配能力，同时允许系统在不同生成模块之间复用同一基座。

## 数据组织与损失

同一影像对的多参考描述保持在同一数据划分，防止内容近似的参考答案跨越训练集与测试集。文本经过空白、大小写、标点和异常重复清洗；聊天模板明确 T1/T2 顺序。训练仅对答案 token 计算自回归交叉熵，提示词、图像占位符和填充 token 均由损失掩码排除。

## 训练与搜索

```bash
python -m modules.change_captioning.scripts.train --config modules/change_captioning/configs/training.yaml
```

搜索覆盖 LoRA 秩 16/32、缩放系数 32/64、注意力投影与注意力加前馈层两类注入范围，并比较随机种子 17/42/73。每个配置使用独立输出目录，选择指标以验证集 CIDEr-D 为主，BLEU、METEOR、ROUGE-L、描述长度和重复率用于辅助判断。

## 评测

```bash
python -m modules.change_captioning.scripts.evaluate --config modules/change_captioning/configs/default.yaml
```

评测保存每个影像对的模型原始输出和全部参考描述，再计算语料级文本指标。不同实现的分词、词干化和 CIDEr-D 参数会影响绝对值，跨论文比较时必须同时说明实现与语料预处理。

## 权重

基础模型恢复到 `models/Qwen2-VL-2B-Instruct/`，LoRA 适配器恢复到 `modules/change_captioning/weights/`。
## 实现文件索引

- 模块实现：`modules/change_captioning/src/`
- 训练与评测入口：`modules/change_captioning/scripts/`
- 模块配置：`modules/change_captioning/configs/`
- 单元测试：`modules/change_captioning/tests/`
- 输入输出约束：[结构化接口说明](../schemas/change-captioning.md)
