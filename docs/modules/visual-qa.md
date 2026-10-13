# 视觉问答模块详细设计
## 功能与接口

模块接收遥感影像与自然语言问题，返回简洁答案。问题覆盖地物存在性、属性、数量、空间关系和场景语义；结构化输出同时保留原问题、原始答案与规范化答案，便于审计。

## 模型与数据策略

模块以 Qwen2-VL-2B-Instruct 为基座，使用 QLoRA 更新注意力适配器。训练数据先执行答案词表规范化、问题类型识别与异常样本清理，再对低频题型实施受控再平衡和弱图像增强。图像、问题和答案通过固定聊天模板组织，只有答案 token 参与损失计算。

```bash
python -m modules.visual_qa.scripts.train --config modules/visual_qa/configs/training.yaml
```

搜索比较纯净数据与弱增强再平衡方案、学习率 1e-4/2e-4 和随机种子 17/42/73。模型选择使用按问题类型宏平均的规范化准确率，避免样本量较大的题型主导总体结果。

## 答案规范化与评测

规范化仅执行确定性的大小写、首尾空白、标点、数字表达和允许的同义形式映射，不调用在线模型。评测同时报告原始精确匹配、规范化准确率和题型分组结果。

```bash
python -m modules.visual_qa.scripts.evaluate --config modules/visual_qa/configs/default.yaml
```

对于只生成一个答案 token 的样本，解码速度不具有稳定统计意义，因此 token/s 记为不适用；端到端时延和首 token 时延应单独测量。

## 权重

基础模型恢复到 `models/Qwen2-VL-2B-Instruct/`，适配器恢复到 `modules/visual_qa/weights/`。
## 实现文件索引

- 模块实现：`modules/visual_qa/src/`
- 训练与评测入口：`modules/visual_qa/scripts/`
- 模块配置：`modules/visual_qa/configs/`
- 单元测试：`modules/visual_qa/tests/`
- 输入输出约束：[结构化接口说明](../schemas/visual-qa.md)
