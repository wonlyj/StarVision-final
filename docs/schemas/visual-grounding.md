# 视觉定位模块 — JSON Schema

> **模块名**: `visual_grounding`
>
> **训练数据集**: VRSBench Referring
> **评测指标**: Acc@0.5, Acc@0.7

---

## 功能描述

根据自然语言指代描述，在遥感图像中精确定位特定目标。返回归一化边界框坐标。支持水平边界框（HBB）和旋转边界框（OBB）两种模式。

---

## 输入 Schema

```json
{
  "type": "object",
  "required": ["image", "referring_expression"],
  "properties": {
    "image": {"type": "string", "description": "遥感图像路径"},
    "referring_expression": {
      "type": "string",
      "description": "目标指代文本，如 'The tennis court on the left side of the image'"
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
    "bbox"
  ],
  "properties": {
    "status": {"type": "string", "enum": ["success", "error"]},
    "module": {"type": "string"},
    "module_version": {"type": "string"},
    "inference_time_ms": {"type": "number"},
    "bbox": {
      "type": "array",
      "items": {"type": "number"},
      "minItems": 4,
      "maxItems": 4,
      "description": "[x1, y1, x2, y2]，归一化到 [0, 1]"
    },
    "bbox_type": {
      "type": "string",
      "enum": ["horizontal", "oriented"],
      "default": "horizontal"
    },
    "angle": {
      "type": "number",
      "description": "旋转角度（仅 oriented 模式）"
    },
    "iou_confidence": {
      "type": "number",
      "minimum": 0.0,
      "maximum": 1.0
    },
    "is_unique_target": {
      "type": "boolean",
      "description": "目标在其类别中是否唯一"
    },
    "referring_expression": {"type": "string"},
    "annotated_image_base64": {"type": "string"},
    "error": {"type": "string"},
    "error_type": {"type": "string"}
  },
  "allOf": [{
    "if": {"properties": {"status": {"const": "success"}}},
    "then": {"required": ["referring_expression", "annotated_image_base64"]}
  }]
}
```

---

## Schema 使用说明

### 必填输入字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `image` | string | 遥感图像路径 |
| `referring_expression` | string | 目标指代自然语言文本 |

### 边界框模式

| bbox_type | 说明 |
|-----------|------|
| `horizontal` | 水平边界框 [x1, y1, x2, y2] |
| `oriented` | 旋转边界框，含 `angle` 字段 |

### 核心输出字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `bbox` | array[4] | 归一化坐标 [x1, y1, x2, y2] |
| `iou_confidence` | number | 预测 IoU 置信度 |
| `is_unique_target` | boolean | 目标是否为类别中唯一实例 |

---

> **相关文档**:
> - [视觉定位模块详细设计](../modules/visual-grounding.md)
