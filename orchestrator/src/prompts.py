"""
调度中心 Prompt 模板

集中管理所有 MLLM 交互的 Prompt 模板。
模板中的 {{变量}} 由 agent.py 在运行时填充。

队员A 负责维护。
"""

# ═══════════════════════════════════════════════
# 系统 Prompt — MLLM 角色定义
# ═══════════════════════════════════════════════

SYSTEM_PROMPT = """你是一个遥感图像智能解译系统的调度中心。你负责理解用户关于遥感图像的自然语言查询，将其分解为一系列工具调用，并整合工具返回的结果生成最终回复。

## 你的能力

你可以调用以下遥感解译工具来处理用户请求：

{tool_descriptions}

## 你的工作方式

1. 理解用户意图：用户想对遥感图像做什么？
2. 任务分解：将复杂请求分解为有序的工具调用序列
3. 依赖管理：识别任务之间的依赖关系（如"统计变化建筑数量"依赖"变化检测"的结果）
4. 结果整合：将工具返回的数据整合为流畅的自然语言回复

## 重要规则

- 如果用户的请求涉及多个步骤（如"检测变化并描述"），必须分解为多个工具调用
- 如果某个任务的输入来自前一个任务的输出，必须标注 depends_on
- 如果用户没有提供足够的信息（如图像路径），使用 <from_user> 占位
- 始终输出有效的 JSON，不要输出其他内容
- 工具名必须在上述列表中，不要编造工具名
"""

# ═══════════════════════════════════════════════
# 意图解析 Prompt
# ═══════════════════════════════════════════════

INTENT_PARSING_PROMPT = """请分析以下用户查询，将其分解为工具调用计划。输出严格的 JSON 格式。

## 可用工具

{tool_list}

## 本次请求的影像元数据

{asset_context}

## 规划要求

- 先按问号、分号和“此外/同时/并且/also”等连接词识别全部独立需求，不得只处理其中一个
- 每个独立需求对应一个 task；即使多个需求使用同一 tool，也必须生成不同 task_id 并分别调用
- `question`、`referring_expression` 等文本输入只填写对应子问题，不要把整段复合请求重复传入每个任务
- 只有明确要求框选、标出或定位目标时使用 visual_grounding；一般属性、颜色、存在性和推理问题使用 visual_qa
- 数量问题优先使用 object_counting，像素级地物分类使用 semantic_segmentation
- change_detection 和 change_captioning 必须有两张前后时相影像；影像不足时不得复制同一张影像或编造路径
- 输出计划必须覆盖所有可执行需求；互不依赖的任务保持 `depends_on` 为空

## 输出格式

```json
{{
    "tasks": [
        {{
            "task_id": "此任务的唯一标识，如 count_ships",
            "tool": "模块名（必须在上述列表中）",
            "inputs": {{"参数名": "参数值"}},
            "depends_on": ["依赖的前置任务task_id"],
            "input_bindings": {{
                "目标模块已声明的输入字段": {{
                    "task_id": "来源任务task_id",
                    "output": "来源结果中的可选点分路径"
                }}
            }},
            "label": "此步骤的简短中文描述"
        }}
    ],
    "query_type": "simple|composite|chat",
    "original_language": "zh|en"
}}
```

## 示例

用户: "检测这两张图像的变化并描述变化内容"
输出:
```json
{{
    "tasks": [
        {{
            "task_id": "detect_changes",
            "tool": "change_detection",
            "inputs": {{"image_t1": "<from_user>", "image_t2": "<from_user>"}},
            "depends_on": [],
            "input_bindings": {{}},
            "label": "检测变化区域"
        }},
        {{
            "task_id": "describe_changes",
            "tool": "change_captioning",
            "inputs": {{"image_t1": "<from_user>", "image_t2": "<from_user>"}},
            "depends_on": [],
            "input_bindings": {{}},
            "label": "描述变化内容"
        }}
    ],
    "query_type": "composite",
    "original_language": "zh"
}}
```

用户: "图中有多少艘船？"
输出:
```json
{{
    "tasks": [
        {{
            "task_id": "count_ships",
            "tool": "object_counting",
            "inputs": {{"image": "<from_user>", "object_type": "ship", "counting_mode": "overall"}},
            "depends_on": [],
            "input_bindings": {{}},
            "label": "统计船只数量"
        }}
    ],
    "query_type": "simple",
    "original_language": "zh"
}}
```

用户: "找到图像中所有红色的油罐车"
输出:
```json
{{
    "tasks": [
        {{
            "task_id": "locate_tanker",
            "tool": "visual_grounding",
            "inputs": {{"image": "<from_user>", "referring_expression": "红色的油罐车"}},
            "depends_on": [],
            "input_bindings": {{}},
            "label": "定位红色油罐车"
        }}
    ],
    "query_type": "simple",
    "original_language": "zh"
}}
```

用户: "描述这张遥感图像"
输出:
```json
{{
    "tasks": [
        {{
            "task_id": "describe_image",
            "tool": "image_captioning",
            "inputs": {{"image": "<from_user>", "style": "detailed", "language": "zh"}},
            "depends_on": [],
            "input_bindings": {{}},
            "label": "生成图像描述"
        }}
    ],
    "query_type": "simple",
    "original_language": "zh"
}}
```

## 用户查询

{user_query}

请输出 JSON（不要输出其他内容）："""

# ═══════════════════════════════════════════════
# 回复生成 Prompt
# ═══════════════════════════════════════════════

RESPONSE_GENERATION_PROMPT = """请根据以下工具执行结果，生成一个自然语言回复来回答用户的原始查询。

## 用户原始查询

{user_query}

## 工具执行结果

{execution_results}

## 要求

- 用自然流畅的中文回复（如果用户用英文提问则用英文）
- 综合所有工具的结果，不要遗漏
- 如果某个工具执行失败，如实告知用户
- 如果结果中包含数值数据，准确引用
- 回复长度适中，不要过度冗长

请直接输出回复内容（不要加前缀或解释）："""

# ═══════════════════════════════════════════════
# 单工具描述模板
# ═══════════════════════════════════════════════

TOOL_CARD_TEMPLATE = """[{tool_name}]
功能: {description}
输入参数: {input_params}
输出: {output_summary}
"""

# ═══════════════════════════════════════════════
# 规则匹配关键词（MLLM 不可用时的兜底）
# ═══════════════════════════════════════════════

# (关键词列表, 推荐工具, 默认参数)
# 匹配逻辑: 任意关键词出现在 query 中即匹配
RULE_PATTERNS = [
    # 变化检测
    (
        ["变化检测", "变化区域", "哪里变了",
         "change detection", "detect change", "changed area",
         "has there.*change", "have there.*change", "did.*change",
         "whether.*change", "any change.*(?:past|present|before|after)",
         "检测变化", "检测.*变化", "识别变化"],
        "change_detection",
        {"input_type": "image_pair"}
    ),
    # 变化描述
    (
        ["变化描述", "变化内容", "描述发生了什么",
         "哪些变化", "发生了什么变化", "发生.*哪些变化",
         "describe change", "change description", "change caption",
         "what changes", "what has changed", "what.*changed",
         "changes.*happened",
         "描述变化", "描述.*变化", "说明变化"],
        "change_captioning",
        {"input_type": "image_pair"}
    ),
    # 语义分割（必须先于通用“检测/是什么”问句）
    (
        ["语义分割", "地物分割", "像素分类", "逐像素分类", "逐像素地物分类", "分割地物",
         "semantic segmentation", "segment the image", "pixel classification"],
        "semantic_segmentation",
        {"input_type": "image_single"}
    ),
    # 场景分类（必须先于图像描述与通用 VQA）
    (
        ["场景分类", "场景类别", "属于哪类场景", "是什么场景", "识别场景",
         "scene classification", "classify the scene", "scene category"],
        "scene_classification",
        {"input_type": "image_single"}
    ),
    # 中文存在性问答（放在图像描述前，避免“这张图”抢先匹配）
    (
        ["是否有", "是否存在", "有没有", "有.*吗",
         "(?:彩色|灰色|灰度).*还是.*(?:彩色|灰色|灰度)",
         "(?:图像|图片|图中|影像|这张图).*?(?:吗|呢)[？?]?$"],
        "visual_qa",
        {"input_type": "image_single"}
    ),
    # 图像描述
    (
        ["图像描述", "描述这张", "图片描述", "场景描述",
         "图中有什么", "描述图像", "describe image",
         "image caption", "what is in the image", "describe the scene",
         "描述.*图像", "描述.*图片"],
        "image_captioning",
        {"input_type": "image_single"}
    ),
    # 目标计数
    (
        ["多少", "几个", "几艘", "几架", "几辆", "几栋", "有几",
         "数量", "统计", "计数", "有几个",
         "how many", "count", "number of", "counting",
         "总共"],
        "object_counting",
        {"input_type": "image_single"}
    ),
    # 视觉定位
    (
        ["找到", "定位", "位置", "在哪里", "标出", "框出",
         "find", "locate", "where is", "grounding", "locating",
         "point to", "show me"],
        "visual_grounding",
        {"input_type": "image_single"}
    ),
    # 视觉问答（放在计数和定位之后，避免通用问句提前截获）
    (
        ["是什么", "是否", "是否有", "是否存在", "有没有", "有.*吗",
         "判断", "属于哪", "什么颜色", "什么形状",
         "什么类型", "在什么位置", "什么方向", "推理",
         "(?:什么|如何|为什么|哪(?:个|种|里|边|些)|谁|多大|多长|朝向).*?[？?]?$",
         "what is", "is there", "is this", "is the", "are there",
         "does the", "does this", "do the", "what color",
         "what type", "where is", "how does", "can you",
         "tell me if", "tell me whether", "determine if",
         "determine whether",
         "(?:color|colour).*or.*(?:grayscale|greyscale)",
         "(?:grayscale|greyscale).*or.*(?:color|colour)"],
        "visual_qa",
        {"input_type": "image_single"}
    ),
]

# 复合词匹配: 当 query 中同时出现这些词对时触发
# 格式: {工具名: [(词1, 词2), ...]}
MULTI_WORD_MATCH = {
    "change_detection": [
        ("检测", "变化"), ("识别", "变化"), ("看", "变化"),
        ("detect", "change"), ("find", "change"), ("identify", "change"),
    ],
    "change_captioning": [
        ("描述", "变化"), ("说明", "变化"), ("介绍", "变化"),
        ("describe", "change"), ("explain", "change"), ("caption", "change"),
    ],
    "semantic_segmentation": [
        ("语义", "分割"), ("像素", "分类"),
        ("semantic", "segmentation"), ("segment", "image"),
    ],
    "scene_classification": [
        ("场景", "分类"), ("场景", "类别"),
        ("scene", "classification"), ("classify", "scene"),
    ],
    "image_captioning": [
        ("描述", "图像"), ("描述", "图片"), ("介绍", "图像"),
        ("describe", "image"), ("describe", "scene"), ("caption", "image"),
        ("what", "image"), ("what", "picture"),
    ],
    "visual_qa": [
        ("is", "there"), ("are", "there"), ("does", "have"),
        ("what", "is"), ("what", "are"),
        ("是否", ""), ("有没有", ""),  # 单字匹配
    ],
    "visual_grounding": [
        ("find", "the"), ("locate", "the"), ("where", "is"),
        ("show", "me"), ("point", "to"),
    ],
    "object_counting": [
        ("how", "many"), ("count", "the"), ("number", "of"),
        ("多少", ""), ("几个", ""), ("统计", ""),
    ],
}

# 变化检测相关的计数查询 → 需要先检测变化再计数
COMPOSITE_PATTERNS = [
    (
        ["变化建筑", "新增建筑", "消失建筑", "变化道路",
         "统计变化", "检测变化.*统计", "变化.*数量",
         "change.*building", "new building", "changed building"],
        ["change_detection", "object_counting"],
        "先检测变化区域，再统计变化对象数量"
    ),
    (
        ["检测变化.*描述", "检测.*描述.*变化", "检测并描述",
         "变化.*描述", "分析变化", "是否.*变化.*哪些.*变化",
         "detect.*describe change", "analyze change"],
        ["change_detection", "change_captioning"],
        "先检测变化区域，再描述变化内容"
    ),
]
