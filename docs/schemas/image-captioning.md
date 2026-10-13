# 图像描述模块 — JSON Schema

> **模块名**: `image_captioning`
>
> **训练数据集**: VRSBench
> **本次报告指标**: BLEU-1/2/3/4, METEOR, ROUGE_L, CIDEr, 平均生成长度

---

## 功能描述

输入单张遥感图像，输出3-7句详细描述文本。覆盖物体类型、数量、颜色、大小、位置和
场景特征。模块可复用项目 MLLM 基座文件，但必须加载自己的 LoRA adapter 并独立完成
推理。

---

## 输入 Schema

```json
{
  "type": "object",
  "required": ["image"],
  "properties": {
    "image": {"type": "string", "description": "遥感图像路径"},
    "language": {
      "type": "string",
      "enum": ["zh", "en"],
      "default": "zh"
    },
    "style": {
      "type": "string",
      "enum": ["detailed", "concise", "bullet_points"],
      "default": "detailed"
    }
  },
  "additionalProperties": false
}
```

---

## 输出 Schema

```json
{
  "type": "object",
  "required": [
    "status",
    "module",
    "module_version",
    "inference_time_ms",
    "caption"
  ],
  "properties": {
    "status": {"type": "string", "enum": ["success", "error"]},
    "module": {"type": "string"},
    "module_version": {"type": "string"},
    "inference_time_ms": {"type": "number"},
    "caption": {"type": "string", "minLength": 1},
    "language": {"type": "string", "enum": ["zh", "en"]},
    "word_count": {"type": "integer"},
    "style": {"type": "string"},
    "error": {"type": "string"},
    "error_type": {"type": "string"}
  }
}
```

---

## Schema 使用说明

### 必填输入字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `image` | string | 遥感图像路径 |

### 输出风格选项

| style | 说明 |
|-------|------|
| `detailed` | 详细描述（3-7句，目标50词以上） |
| `concise` | 简洁描述（1-2句） |
| `bullet_points` | 要点列表格式 |

### 核心输出字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `caption` | string | 图像描述文本 |
| `language` | string | 输出语言 |
| `word_count` | integer | 描述词数 |

`language` 是实际输出语言契约，不只是元数据。若任务适配器生成的文本与请求语言不一致，实现会
复用基础 MLLM 做忠实翻译并再次校验；无法满足时返回错误，不得用错误语言文本伪装成功。

---

> **相关文档**:
> - [图像描述模块详细设计](../modules/image-captioning.md)
