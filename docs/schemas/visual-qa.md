# 视觉问答模块 — JSON Schema

> **模块名**: `visual_qa`
>
> **训练数据集**: VRSBench (主) + MME-RealWorld RS (辅)
> **评测指标**: Accuracy (10类分项 + 整体)

---

## 功能描述

回答关于遥感图像的自然语言问题。支持10种问题类型：类别、存在性、数量、颜色、形状、大小、位置、方向、场景、推理。引入 `refusal` 机制——当模型无法在图像中找到相关信息时诚实拒答。

---

## 输入 Schema

```json
{
  "type": "object",
  "required": ["image", "question"],
  "properties": {
    "image": {"type": "string", "description": "遥感图像路径"},
    "question": {"type": "string", "description": "自然语言问题"},
    "question_type": {
      "type": "string",
      "enum": [
        "object_category", "presence", "quantity",
        "color", "shape", "size", "position",
        "direction", "scene", "reasoning"
      ],
      "description": "问题类型（可选，帮助模型选择推理策略）"
    },
    "language": {
      "type": "string",
      "enum": ["zh", "en"],
      "default": "zh"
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
    "answer"
  ],
  "properties": {
    "status": {"type": "string", "enum": ["success", "error"]},
    "module": {"type": "string"},
    "module_version": {"type": "string"},
    "inference_time_ms": {"type": "number"},
    "answer": {
      "type": "string",
      "description": "答案文本（单词或短语）"
    },
    "question_type": {
      "type": "string",
      "enum": [
        "object_category", "presence", "quantity",
        "color", "shape", "size", "position",
        "direction", "scene", "reasoning"
      ]
    },
    "confidence": {
      "type": "number",
      "minimum": 0.0,
      "maximum": 1.0
    },
    "refusal": {
      "type": "boolean",
      "description": "模型是否无法回答（对应E选项机制）"
    },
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
| `question` | string | 自然语言问题 |

### 10种问题类型

| 类型 | 示例问题 |
|------|---------|
| `object_category` | "图像中有什么类型的车辆？" |
| `presence` | "图像中是否有船只？" |
| `quantity` | "图像中有多少栋建筑？" |
| `color` | "那辆汽车是什么颜色？" |
| `shape` | "那个操场是什么形状？" |
| `size` | "那个建筑有多大？" |
| `position` | "网球场在图像的什么位置？" |
| `direction` | "道路延伸向哪个方向？" |
| `scene` | "这张图像属于什么场景？" |
| `reasoning` | "为什么这个地方适合建港口？" |

### 核心输出字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `answer` | string | 答案文本 |
| `confidence` | number | 置信度（0-1） |
| `refusal` | boolean | 是否拒答（E选项等价） |

Web API 不要求前端填写 `question_type`，该字段由模块依据问题内容推断；直接调用模块或执行固定
评测协议时仍可显式传入。`language` 约束实际答案文本，数字等不含自然语言文字的答案视为语言中性。

---

> **相关文档**:
> - [视觉问答模块详细设计](../modules/visual-qa.md)
