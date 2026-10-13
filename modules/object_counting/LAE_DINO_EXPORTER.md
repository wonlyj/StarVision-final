# LAE-DINO 教师模型导出与蒸馏数据构造

## 1. 作用

目标计数模块使用 LAE-DINO 作为离线教师模型，为学生网络生成检测框、类别和置信度软标签。教师模型不进入在线推理路径；部署仅依赖轻量学生权重。

## 2. 输入准备

导出前应固定原始影像清单、类别映射、教师模型身份和预处理参数。每条样本至少包含稳定的 `sample_id`、影像路径和目标类别。若数据由多个来源组成，应先统一类别名称并消除重复样本。

## 3. 导出命令

```bash
python -m modules.object_counting.scripts.export_lae_dino_teacher prepare \
  --config modules/object_counting/configs/training.yaml \
  --output-root <OUTPUT_ROOT>

python -m modules.object_counting.scripts.export_lae_dino_teacher run \
  --config modules/object_counting/configs/training.yaml \
  --output-root <OUTPUT_ROOT>

python -m modules.object_counting.scripts.export_lae_dino_teacher finalize \
  --config modules/object_counting/configs/training.yaml \
  --output-root <OUTPUT_ROOT>
```

`prepare` 冻结样本清单与教师配置；`run` 执行批量教师推理；`finalize` 检查覆盖率、文件完整性和统计分布，并生成供学生训练读取的清单。不同代码、数据、教师权重或参数组合必须使用不同的 `<OUTPUT_ROOT>`。

## 4. 质量控制

- 每个输入 `sample_id` 必须且只能产生一条导出记录。
- 坐标统一为配置规定的像素坐标或归一化坐标，并记录影像宽高。
- 无检测结果也应保留显式空列表，不能静默丢弃样本。
- 检查置信度分布、每类框数量、越界框、零面积框和异常密集框。
- 只在全部清单样本完成后生成可用于蒸馏的教师清单；抽样运行仅用于功能检查。

## 5. 学生蒸馏

学生训练同时使用真实标注监督和教师软目标。总损失可写为：

```text
L = L_supervised + lambda_distill * L_distill
```

其中 `L_supervised` 包含检测分类、框回归和计数一致性约束，`L_distill` 约束学生输出接近教师框、类别概率或中间表征，`lambda_distill` 为蒸馏权重。搜索比较 0.1、0.3、0.5，并以验证集 MAE、精确计数率和 RMSE 决定配置。

## 6. 可复现性

导出目录应保留样本清单、配置、教师模型校验值、运行摘要和最终教师清单。模型权重与大体积中间特征放在外部模型或训练资产目录，不提交到普通源代码版本控制。
