# 变化检测模块 — JSON Schema

> **模块名**: `change_detection`
>
> **训练数据集**: LEVIR-MCI
> **评测指标**: MIoU

---

## 功能描述

输入双时相遥感图像，输出像素级变化区域掩码。检测两期图像之间的地表变化（道路、建筑），返回变化掩码图和变化目标列表。

---

## 输入 Schema

```json
{
  "type": "object",
  "required": ["image_t1", "image_t2"],
  "properties": {
    "image_t1": {
      "type": "string",
      "description": "时相1图像路径（早期）"
    },
    "image_t2": {
      "type": "string",
      "description": "时相2图像路径（晚期）"
    },
    "return_mask_image": {
      "type": "boolean",
      "default": true,
      "description": "是否返回 base64 编码的掩码图像"
    },
    "confidence_threshold": {
      "type": "number",
      "minimum": 0.0,
      "maximum": 1.0,
      "default": 0.5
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
    "change_mask_data"
  ],
  "properties": {
    "status": {
      "type": "string",
      "enum": ["success", "error"]
    },
    "module": {"type": "string"},
    "module_version": {"type": "string"},
    "inference_time_ms": {"type": "number"},
    "change_mask_data": {
      "type": "object",
      "description": "变化掩码数据",
      "required": ["mask_array_shape", "classes"],
      "properties": {
        "mask_base64": {
          "type": "string",
          "description": "base64编码的二值PNG预览（0=背景,255=变化）"
        },
        "mask_array_shape": {
          "type": "array",
          "items": {"type": "integer"},
          "minItems": 2,
          "maxItems": 2
        },
        "classes": {
          "type": "array",
          "items": {
            "type": "object",
            "properties": {
              "id": {"type": "integer"},
              "name": {"type": "string"},
              "pixel_count": {"type": "integer"}
            }
          }
        }
      }
    },
    "changed_objects": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["class_name", "count"],
        "properties": {
          "class_name": {
            "type": "string",
            "enum": ["road", "building"]
          },
          "count": {"type": "integer", "minimum": 0},
          "bbox_list": {
            "type": "array",
            "items": {
              "type": "array",
              "items": {"type": "number"},
              "minItems": 4,
              "maxItems": 4
            }
          },
          "total_area_pixels": {"type": "integer"}
        }
      }
    },
    "estimated_miou": {
      "type": "number",
      "description": "模型置信度估计的MIoU",
      "minimum": 0.0,
      "maximum": 1.0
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
| `image_t1` | string | 时相1图像路径（早期时间点） |
| `image_t2` | string | 时相2图像路径（晚期时间点） |

### 核心输出字段

| 字段 | 类型 | 说明 |
|------|------|------|
| `change_mask_data.mask_base64` | string | 可见二值变化预览的 base64 编码 PNG（0=背景，255=变化） |
| `change_mask_data.classes` | array | 二分类语义（background/change）的像素统计；类别 ID 仍为 0/1 |
| `changed_objects` | array | 逐变化物体的 bbox 和面积 |
| `estimated_miou` | number | 模型自估 MIoU |

---

> **相关文档**:
> - [变化检测模块详细设计](../modules/change-detection.md)
