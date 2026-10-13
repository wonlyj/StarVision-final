# 语义分割模块 — JSON Schema

> 模块名：`semantic_segmentation`
> 训练数据集：ISPRS Potsdam（LOGCAN++ 切片的非破坏性修复派生集）
> 首要指标：mIoU；辅助指标：Pixel Accuracy、逐类 IoU

## 输入

```json
{
  "type": "object",
  "required": ["image"],
  "properties": {
    "image": {"type": "string", "minLength": 1, "description": "遥感图像路径"}
  },
  "additionalProperties": false
}
```

## 输出

```json
{
  "type": "object",
  "required": ["status", "module", "module_version", "inference_time_ms"],
  "properties": {
    "status": {"type": "string", "enum": ["success", "error"]},
    "module": {"type": "string"},
    "module_version": {"type": "string"},
    "inference_time_ms": {"type": "number"},
    "mask_png_base64": {"type": "string"},
    "preview_png_base64": {"type": "string"},
    "overlay_png_base64": {"type": "string"},
    "mask_width": {"type": "integer", "minimum": 1},
    "mask_height": {"type": "integer", "minimum": 1},
    "classes": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["class_id", "label", "pixel_count", "ratio"],
        "properties": {
          "class_id": {"type": "integer"},
          "label": {"type": "string"},
          "pixel_count": {"type": "integer"},
          "ratio": {"type": "number"}
        }
      }
    },
    "label_map_id": {"type": "string"},
    "error": {"type": "string"},
    "error_type": {"type": "string"}
  },
  "allOf": [{
    "if": {"properties": {"status": {"const": "success"}}},
    "then": {"required": ["mask_png_base64", "preview_png_base64", "overlay_png_base64", "mask_width", "mask_height", "classes", "label_map_id"]},
    "else": {"required": ["error", "error_type"]}
  }]
}
```

## 成功输出说明

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `mask_png_base64` | string | 无损 8-bit 类别索引 PNG；不是彩色预览图 |
| `mask_width` / `mask_height` | integer | 与输入原图一致的尺寸 |
| `classes` | array | 六类的 `class_id`、英文标签、像素数和占比 |
| `label_map_id` | string | 当前为 `isprs-potsdam-6class-v1` |

类别索引依次为不透水面、建筑、低矮植被、树木、车辆、杂项/背景。可视化颜色仅是展示层，
不得代替无损类别索引掩膜参与官方评测。

> 代码事实源：`modules/semantic_segmentation/src/module.py`
