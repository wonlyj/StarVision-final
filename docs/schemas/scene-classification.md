# 场景分类模块 — JSON Schema

> 模块名：`scene_classification`
> 训练数据集：NWPU-RESISC45
> 首要指标：Accuracy；辅助指标：Top-5 Accuracy

## 输入

```json
{
  "type": "object",
  "required": ["image"],
  "properties": {
    "image": {"type": "string", "minLength": 1, "description": "遥感图像路径"},
    "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 1}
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
    "label": {"type": "string"},
    "label_index": {"type": "integer", "minimum": 0},
    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    "top_k": {
      "type": "array",
      "minItems": 1,
      "items": {
        "type": "object",
        "required": ["label", "label_index", "confidence"],
        "properties": {
          "label": {"type": "string"},
          "label_index": {"type": "integer"},
          "confidence": {"type": "number"}
        }
      }
    },
    "label_map_id": {"type": "string"},
    "error": {"type": "string"},
    "error_type": {"type": "string"}
  },
  "allOf": [{
    "if": {"properties": {"status": {"const": "success"}}},
    "then": {"required": ["label", "label_index", "confidence", "top_k", "label_map_id"]},
    "else": {"required": ["error", "error_type"]}
  }]
}
```

## 成功输出说明

除 `BaseModule` 的四个公共字段外，成功结果包含：

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `label` | string | Top-1 场景类别 |
| `label_index` | integer | 版本化类别表中的索引 |
| `confidence` | number | Top-1 softmax 概率 |
| `top_k` | array | `label`、`label_index`、`confidence` 列表 |
| `label_map_id` | string | 类别表身份；NWPU 当前为 `nwpu-resisc45-v1` |

类别表不写死在请求 Schema 中，由 checkpoint 和生成的 `label_map.json` 共同锁定。

`top_k` 表示返回多少个候选场景类别，并不表示一幅图中必须存在多少类场景。默认值为 `1`，只返回
主分类；需要查看备选类别时，调用方可显式提高该值。

> 代码事实源：`modules/scene_classification/src/module.py`
