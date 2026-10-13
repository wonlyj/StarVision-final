# 变化描述模块 — JSON Schema

> **模块名**: `change_captioning`
>
> **训练数据集**: LEVIR-MCI
> **评测指标**: BLEU-4, METEOR, ROUGE_L, CIDEr-D

---

## 功能描述

输入双时相遥感图像，输出描述变化内容的自然语言文本（中文或英文）。模块可复用项目
MLLM 基座文件，但必须加载自己的 LoRA adapter 并独立完成推理，不得把任务回调给调度
中心。

---

## 输入 Schema

```json
{
  "type": "object",
  "required": ["image_t1", "image_t2"],
  "properties": {
    "image_t1": {"type": "string", "description": "时相1图像路径"},
    "image_t2": {"type": "string", "description": "时相2图像路径"},
    "language": {
      "type": "string",
      "enum": ["zh", "en"],
      "default": "zh"
    },
    "detailed": {
      "type": "boolean",
      "default": true,
      "description": "是否生成详细描述"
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
    "caption": {
      "type": "string",
      "description": "变化描述文本",
      "minLength": 1
    },
    "language": {"type": "string", "enum": ["zh", "en"]},
    "word_count": {"type": "integer"},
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
| `image_t1` | string | 时相1图像路径（早期） |
| `image_t2` | string | 时相2图像路径（晚期） |

### 核心输出字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `caption` | string | 变化描述文本（1-3句） |
| `language` | string | 输出语言 |
| `word_count` | integer | 描述词数 |

`language` 是实际输出语言契约，不只是元数据。若任务适配器生成的文本与请求语言不一致，实现会
复用基础 MLLM 做忠实翻译并再次校验；无法满足时返回错误，不得用错误语言文本伪装成功。

---

> **相关文档**:
> - [变化描述模块详细设计](../modules/change-captioning.md)
