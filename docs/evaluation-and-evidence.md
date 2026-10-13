# StarVision 评测结果与证据索引

## 1. 证据分类

StarVision 将结果分为四类并分别解释：公开数据集全量评测用于报告任务精度；MME-Real-RS 与 XLRS-Bench-lite 用于考察复杂遥感场景下的压力表现；固定样本验收用于验证真实权重能否沿默认路径运行；基线与消融实验用于解释模块设计的增益。固定样本验收不等同于公开测试集全量成绩。

## 2. 结果目录

| 能力或评测 | 结果位置 | 主要内容 |
| --- | --- | --- |
| 变化检测 | `evaluation/results/change_detection/` | 二分类像素指标、预测掩膜与运行证据 |
| 变化描述 | `evaluation/results/change_captioning/` | 文本生成指标、逐样本预测与引用答案 |
| 图像描述 | `evaluation/results/image_captioning/` | 文本生成指标与逐样本输出 |
| 视觉问答 | `evaluation/results/visual_qa/` | 精确匹配、规范化准确率与题型统计 |
| 视觉定位 | `evaluation/results/visual_grounding/` | 平均 IoU、Acc@0.5、Acc@0.7 与逐样本框 |
| 目标计数 | `evaluation/results/object_counting/` | MAE、RMSE、精确计数率与逐样本计数 |
| 场景分类 | `evaluation/results/scene_classification/` | 总体准确率、宏平均 F1 与类别统计 |
| 语义分割 | `evaluation/results/semantic_segmentation/` | 完整瓦片 mIoU、像素准确率与预测掩膜 |
| 基线与消融 | `evaluation/results/ablations/` | 对照配置、指标及逐样本产物 |
| XLRS-Bench-lite | `evaluation/results/xlrs-bench-lite/` | 13 项已执行压力测评结果 |
| 洪涝灾损变化描述 | `evaluation/results/flood_change_captioning/` | 480 对冻结测试预测、引用答案、文本指标与搜索摘要 |

## 3. 指标口径

变化检测和语义分割的预测掩膜按样本保留，既支持重新聚合像素指标，也便于抽查边界与类别错误。变化检测采用背景/变化二分类，不应与原论文三分类口径混写。文本生成指标由预测与多参考答案计算；视觉问答先执行可追踪的答案规范化；视觉定位和计数分别以框重叠与数值误差统计。洪涝扩展的冻结测试共 480 对样本，整体 BLEU-1 为 0.182152、BLEU-2 为 0.069519、METEOR 为 0.234598、ROUGE-L 为 0.135710、CIDEr-D 为 0.056863。

资源测量必须区分设备级显存与进程级显存。平均时延、P95、首 token 时延和解码速度只引用相应测量文件中明确记录的样本数、预热次数、统计范围与聚合方法；单 token 视觉问答输出不计算 token/s。

## 4. 复核顺序

建议先读取各结果目录中的 `claim.json` 或 `result.json`，再检查逐样本预测、引用答案、日志和可视化产物。需要复算时，使用 `evaluation/protocols/` 中的协议与 `evaluation/tasks/` 中的入口，确保数据划分、标签映射、忽略类别和聚合规则保持一致。
