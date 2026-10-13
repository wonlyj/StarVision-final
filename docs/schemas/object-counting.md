# 目标计数模块 — JSON Schema

> **模块名**: `object_counting`
>
> **训练数据集**: VRSBench + MME-RealWorld RS
> **压力评测**: XLRS-Bench（仅评测，不参与训练或调参）
> **评测指标**: Accuracy, MAE, RMSE

---

## 功能描述

统计遥感图像中特定类型目标的数量。支持三种计数模式：整图计数（overall）、区域计数（regional）和需推理的计数（with_reasoning）。

---

## 输入 Schema

```json
{
  "type": "object",
  "required": ["image", "object_type"],
  "properties": {
    "image": {"type": "string", "description": "遥感图像路径"},
    "object_type": {
      "type": "string",
      "description": "目标类型，如 'vehicle', 'ship', 'building', 'aircraft', 'harbor'"
    },
    "region": {
      "type": "string",
      "description": "可选：指定区域（自然语言描述），不填则计数整张图像"
    },
    "counting_mode": {
      "type": "string",
      "enum": ["overall", "regional", "with_reasoning"],
      "default": "overall",
      "description": "overall=整图计数, regional=区域计数, with_reasoning=需推理的计数"
    },
    "region_bbox": {
      "type": "array",
      "items": {"type": "number", "minimum": 0.0, "maximum": 1.0},
      "minItems": 4,
      "maxItems": 4,
      "description": "Optional normalized [x1, y1, x2, y2] region"
    },
    "attribute_filters": {
      "type": "object",
      "properties": {
        "color": {
          "type": "string",
          "enum": ["red", "white", "blue", "black", "yellow", "green", "gray", "silver"]
        }
      },
      "required": ["color"],
      "additionalProperties": false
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
    "count",
    "object_type"
  ],
  "properties": {
    "status": {"type": "string", "enum": ["success", "error"]},
    "module": {"type": "string"},
    "module_version": {"type": "string"},
    "inference_time_ms": {"type": "number"},
    "count": {
      "type": "integer",
      "minimum": 0,
      "description": "目标数量"
    },
    "object_type": {"type": "string"},
    "confidence": {
      "type": "number",
      "minimum": 0.0,
      "maximum": 1.0
    },
    "counting_mode": {"type": "string"},
    "detection_details": {
      "type": "array",
      "items": {
        "type": "object",
        "properties": {
          "bbox": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 4,
            "maxItems": 4
          },
          "confidence": {"type": "number"},
          "color_confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0
          },
          "combined_confidence": {
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0
          }
        }
      },
      "description": "逐目标检测详情（可选）"
    },
    "applied_attribute_filters": {
      "type": "object",
      "properties": {"color": {"type": "string"}},
      "additionalProperties": false
    },
    "color_filter_summary": {
      "type": "object",
      "properties": {
        "requested_color": {"type": "string"},
        "candidate_count": {"type": "integer", "minimum": 0},
        "matched_count": {"type": "integer", "minimum": 0},
        "score_threshold": {
          "type": "number",
          "minimum": 0.0,
          "maximum": 1.0
        }
      },
      "additionalProperties": false
    },
    "applied_region_bbox": {
      "type": "array",
      "items": {"type": "number"},
      "minItems": 4,
      "maxItems": 4
    },
    "annotated_image_base64": {"type": "string"},
    "inference_strategy": {
      "type": "string",
      "enum": ["direct", "tiled"]
    },
    "processed_tiles": {"type": "integer", "minimum": 1},
    "error": {"type": "string"},
    "error_type": {"type": "string"}
  },
  "allOf": [{
    "if": {"properties": {"status": {"const": "success"}}},
    "then": {
      "required": [
        "annotated_image_base64",
        "inference_strategy",
        "processed_tiles"
      ]
    }
  }]
}
```

---

## Schema 使用说明

### 必填输入字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `image` | string | 遥感图像路径 |
| `object_type` | string | 目标类型：vehicle, ship, building, aircraft, harbor 等 |

### 计数模式

| counting_mode | 说明 |
|---------------|------|
| `overall` | 整张图像中目标的总数 |
| `regional` | 仅计数指定区域内的目标（`region` 或 `region_bbox` 至少提供一个） |
| `with_reasoning` | 需推理的计数（如"有遮挡的建筑"） |

只传 `region_bbox` 时实现会将未显式设置的 `counting_mode` 归一化为 `regional`；若调用方显式
设置了其他模式，则请求会被拒绝，避免小图直推和大图分块出现不同的区域语义。

通过 Web API 调用时不公开 `counting_mode`：提供 `region` 或 `region_bbox` 即自动使用区域计数，
否则使用整图计数。`object_type` 支持常见中英文目标名称，进入任务队列前统一转换为检测器的规范
英文标签。`counting_mode` 仍保留在独立模块 Schema 中，供直接调用和冻结评测协议使用。

### 核心输出字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `count` | integer | 目标数量 |
| `confidence` | number | 计数置信度 |
| `detection_details` | array | 逐目标检测框（可选） |

---

> **相关文档**:
> - [目标计数模块详细设计](../modules/object-counting.md)
