import json
from contextlib import contextmanager
from types import SimpleNamespace

from orchestrator.src.agent import StarVisionAgent, TaskPlan
from orchestrator.src.execution import ExecutionStep
from orchestrator.src.tool_registry import ToolRegistry


class DummyTool:
    description = "dummy tool"
    version = "0.1.0"
    output_schema = {}
    supported_datasets = []
    weight_files = {}

    def __init__(self, module_name, required, result=None):
        self.module_name = module_name
        self.input_schema = {
            "type": "object",
            "required": required,
            "properties": {
                field: {"type": "string"} for field in required
            },
        }
        self.model = None
        self.calls = []
        self.result = result or {
            "status": "success",
            "module": module_name,
            "module_version": self.version,
            "inference_time_ms": 1.0,
        }

    def _load_model(self):
        self.model = object()
        return self.model

    def __call__(self, inputs):
        self.calls.append(inputs)
        return dict(self.result)

    def get_capability_description(self):
        return self.description


def build_agent():
    schemas = {
        "change_detection": ["image_t1", "image_t2"],
        "change_captioning": ["image_t1", "image_t2"],
        "image_captioning": ["image"],
        "visual_qa": ["image", "question"],
        "visual_grounding": ["image", "referring_expression"],
        "object_counting": ["image", "object_type"],
        "scene_classification": ["image"],
        "semantic_segmentation": ["image"],
    }
    registry = ToolRegistry()
    tools = {}
    for name, required in schemas.items():
        tools[name] = DummyTool(name, required)
        if name == "object_counting":
            tools[name].input_schema["properties"]["attribute_filters"] = {
                "type": "object"
            }
            tools[name].input_schema["properties"]["region_bbox"] = {
                "type": "array"
            }
            tools[name].input_schema["properties"]["counting_mode"] = {
                "type": "string"
            }
        if name in {"change_captioning", "image_captioning", "visual_qa"}:
            tools[name].input_schema["properties"]["language"] = {
                "type": "string",
                "enum": ["zh", "en"],
                "default": "zh",
            }
        registry.register(tools[name])
    return StarVisionAgent(registry, config={}), tools


def test_rule_inputs_keep_text_fields_out_of_image_mapping():
    agent, _ = build_agent()

    count_intent = agent._parse_intent("图中有多少艘船？")
    count_inputs = count_intent["tasks"][0]["inputs"]
    assert count_inputs["image"] == "<from_user>"
    assert count_inputs["object_type"] == "ship"

    qa_intent = agent._parse_intent("图中是否有桥？")
    qa_inputs = qa_intent["tasks"][0]["inputs"]
    assert qa_inputs["question"] == "图中是否有桥？"

    grounding_intent = agent._parse_intent("找到左侧的红色油罐车")
    grounding_inputs = grounding_intent["tasks"][0]["inputs"]
    assert grounding_inputs["referring_expression"] == "找到左侧的红色油罐车"

    resolved = agent._resolve_inputs(
        {
            "image": "<from_user>",
            "question": "<from_user>",
        },
        {"image": "scene.png"},
        "visual_qa",
    )
    assert resolved["image"] == "scene.png"
    assert resolved["question"] == "<from_user>"


def test_explicit_response_language_overrides_query_language() -> None:
    agent, tools = build_agent()

    agent.process_detailed(
        "描述这张遥感图像",
        {"image": "scene.png"},
        response_language="en",
    )

    assert tools["image_captioning"].calls[-1]["language"] == "en"


def test_auto_response_language_uses_the_querys_primary_script() -> None:
    agent, _ = build_agent()

    assert agent._resolve_response_language(
        "Describe the 北京 airport image",
        "auto",
    ) == "en"
    assert agent._resolve_response_language(
        "请描述 NDVI 图像",
        "auto",
    ) == "zh"


def test_wrong_language_mllm_summary_falls_back_to_requested_language(
    monkeypatch,
) -> None:
    agent, _ = build_agent()
    agent._mllm_available = True
    monkeypatch.setattr(
        agent,
        "_call_mllm_text",
        lambda messages: "This response ignored the language request.",
    )
    steps = [
        ExecutionStep(
            plan=TaskPlan(
                "image_captioning",
                {},
                task_id="caption",
            ),
            status="success",
            result={"caption": "一幅遥感图像。"},
        )
    ]

    response = agent._generate_response(
        "请描述图像",
        steps,
        response_language="zh",
    )

    assert "This response" not in response
    assert "完成 1 项任务" in response


def test_auto_route_never_sends_binary_module_payloads_to_mllm(monkeypatch):
    """Generated artifacts stay out of prompts and user-facing text summaries."""
    agent, tools = build_agent()
    tools["semantic_segmentation"].result.update({
        "mask_png_base64": "A" * 20_000,
        "class_statistics": {"building": 0.42},
    })
    agent._mllm_available = True
    agent.config["orchestrator"] = {"use_mllm_response_generation": True}
    captured_messages = []

    def capture_summary(messages):
        captured_messages.extend(messages)
        return ""

    monkeypatch.setattr(agent, "_call_mllm_text", capture_summary)

    result = agent.process_detailed(
        "进行语义分割",
        {"image": "scene.png"},
    )

    prompt = "\n".join(message["content"] for message in captured_messages)
    assert "mask_png_base64" not in prompt
    assert "A" * 100 not in prompt
    assert "mask_png_base64" not in result.response
    assert "class_statistics" in result.response


def test_common_auto_route_skips_mllm_result_regeneration_by_default(
    monkeypatch,
):
    """A completed module should not pay for a second model generation."""
    agent, tools = build_agent()
    tools["semantic_segmentation"].result["classes"] = [
        {"label": "building", "ratio": 0.42}
    ]
    agent._mllm_available = True
    calls = []

    def unexpected_generation(messages):
        calls.append(messages)
        return "unexpected"

    monkeypatch.setattr(agent, "_call_mllm_text", unexpected_generation)

    result = agent.process_detailed(
        "进行语义分割",
        {"image": "scene.png"},
    )

    assert calls == []
    assert "classes" in result.response


def test_rule_counting_extracts_color_attribute() -> None:
    agent, _ = build_agent()

    intent = agent._parse_intent("How many red cars are in the image?")

    assert intent["tasks"][0]["tool"] == "object_counting"
    assert intent["tasks"][0]["inputs"]["object_type"] == "vehicle"
    assert intent["tasks"][0]["inputs"]["attribute_filters"] == {
        "color": "red"
    }


def test_rule_counting_extracts_coarse_region_bbox() -> None:
    agent, _ = build_agent()

    intent = agent._parse_intent(
        "How many red cars are in the bottom right area?"
    )

    inputs = intent["tasks"][0]["inputs"]
    assert inputs["counting_mode"] == "regional"
    assert inputs["region_bbox"] == [0.5, 0.5, 1.0, 1.0]


def test_rule_counting_rejects_unsupported_reference_relation() -> None:
    agent, _ = build_agent()

    for query in (
        "How many red cars are below the white building in the bottom right area?",
        "How many red cars are on the lower right side of the road?",
    ):
        intent = agent._parse_intent(query)

        assert intent["tasks"] == []
        assert intent["query_type"] == "chat"
        assert intent["unsupported_reason"] == "complex_spatial_counting"


def test_composite_rules_use_regex():
    agent, _ = build_agent()
    for query in (
        "检测这两张图像的变化并描述变化内容",
        "请检测并描述这两张图之间的变化",
    ):
        intent = agent._parse_intent(
            query,
            {"image_t1": "before.png", "image_t2": "after.png"},
        )
        assert [task["tool"] for task in intent["tasks"]] == [
            "change_detection",
            "change_captioning",
        ]
        assert intent["query_type"] == "composite"


def test_change_description_does_not_route_to_detection():
    agent, _ = build_agent()

    intent = agent._parse_intent(
        "描述这两张遥感图像发生了什么变化",
        {"image_t1": "before.png", "image_t2": "after.png"},
    )

    assert [task["tool"] for task in intent["tasks"]] == [
        "change_captioning"
    ]


def test_explicit_dual_temporal_change_description_bypasses_mllm(
    monkeypatch,
):
    """A precise common request must not depend on stochastic MLLM routing."""
    agent, _ = build_agent()
    agent._mllm_available = True
    calls = []

    def unexpected_mllm_call(query, images=None):
        calls.append(query)
        return {
            "tasks": [{"tool": "visual_qa", "inputs": {}}],
            "query_type": "simple",
            "original_language": "zh",
        }

    monkeypatch.setattr(agent, "_mllm_parse_intent", unexpected_mllm_call)

    result = agent.process_detailed(
        "前后时相发生了哪些变化?",
        {"image_t1": "before.png", "image_t2": "after.png"},
    )

    assert [step.tool_name for step in result.plan] == ["change_captioning"]
    assert calls == []


def test_process_detailed_records_safe_routing_timing_diagnostics():
    """Operators can separate planning overhead from module execution."""
    agent, _ = build_agent()

    result = agent.process_detailed(
        "进行语义分割",
        {"image": "scene.png"},
    )

    diagnostics = agent.last_routing_diagnostics
    assert diagnostics["source"] == "rules"
    assert diagnostics["task_count"] == len(result.plan) == 1
    assert diagnostics["planning_ms"] >= 0
    assert diagnostics["response_generation"] == "rules"
    assert diagnostics["response_generation_ms"] >= 0
    assert "query" not in diagnostics


def test_compound_change_question_routes_to_detection_and_captioning():
    """Presence plus description intent must preserve both requested tasks."""
    agent, _ = build_agent()

    result = agent.process_detailed(
        "前后时相是否发生了变化? 发生了哪些变化?",
        {"image_t1": "before.png", "image_t2": "after.png"},
    )

    assert [step.tool_name for step in result.plan] == [
        "change_detection",
        "change_captioning",
    ]


def test_english_compound_change_question_bypasses_mllm():
    """Common English temporal questions use the deterministic fast path."""
    agent, _ = build_agent()
    agent._mllm_load_attempted = True

    result = agent.process_detailed(
        "Has there been any change in the past and present? "
        "What changes have happened?",
        {"image_t1": "before.png", "image_t2": "after.png"},
    )

    assert [step.tool_name for step in result.plan] == [
        "change_detection",
        "change_captioning",
    ]
    assert agent.last_routing_diagnostics["source"] == "rules"


def test_auto_route_preserves_independent_counting_and_segmentation_requests():
    """Every independently requested module becomes an execution step."""
    agent, tools = build_agent()

    result = agent.process_detailed(
        "这张图像里面有几架飞机？并且将这张图像进行语义分割",
        {"image": "scene.png"},
    )

    assert [step.tool_name for step in result.plan] == [
        "object_counting",
        "semantic_segmentation",
    ]
    assert tools["object_counting"].calls == [{
        "image": "scene.png",
        "object_type": "airplane",
    }]
    assert tools["semantic_segmentation"].calls == [{"image": "scene.png"}]


def test_bilingual_conjunctions_preserve_each_requested_module():
    """Natural Chinese and English conjunctions decompose into atomic tasks."""
    cases = (
        "统计图中的飞机数量以及进行语义分割",
        "Count the airplanes and segment the image",
    )

    for query in cases:
        agent, _ = build_agent()
        agent._mllm_load_attempted = True
        result = agent.process_detailed(query, {"image": "scene.png"})
        assert [step.tool_name for step in result.plan] == [
            "object_counting",
            "semantic_segmentation",
        ]


def test_counting_and_grounding_request_uses_clause_specific_text_inputs():
    """Counting and box localization remain separate task capabilities."""
    agent, tools = build_agent()

    result = agent.process_detailed(
        "这张图像中有几个篮球场？此外，定位出右侧的篮球场",
        {"image": "scene.png"},
    )

    assert [step.tool_name for step in result.plan] == [
        "object_counting",
        "visual_grounding",
    ]
    assert tools["object_counting"].calls[0]["object_type"] == (
        "basketball-court"
    )
    assert tools["visual_grounding"].calls[0]["referring_expression"] == (
        "定位出右侧的篮球场"
    )
    assert not tools["image_captioning"].calls


def test_auto_route_executes_each_visual_question_with_a_distinct_label():
    """Multiple questions for one module remain separately attributable."""
    agent, tools = build_agent()
    tools["visual_qa"].result.update({
        "answer": "是的",
        "question_type": "scene",
        "confidence": 0.8,
        "refusal": False,
    })

    result = agent.process_detailed(
        "这张图像是彩色的吗？这张图像是由卫星拍的吗？",
        {"image": "scene.png"},
    )

    assert [step.tool_name for step in result.plan] == [
        "visual_qa",
        "visual_qa",
    ]
    assert [call["question"] for call in tools["visual_qa"].calls] == [
        "这张图像是彩色的吗",
        "这张图像是由卫星拍的吗",
    ]
    assert "这张图像是彩色的吗" in result.response
    assert "这张图像是由卫星拍的吗" in result.response


def test_color_or_grayscale_choice_routes_to_visual_qa_without_mllm():
    """A Chinese image-color choice question is visual QA, not captioning."""
    agent, tools = build_agent()
    agent._mllm_load_attempted = True

    query = "这张图像是彩色的还是灰色的？"
    result = agent.process_detailed(query, {"image": "scene.png"})

    assert [step.tool_name for step in result.plan] == ["visual_qa"]
    assert tools["visual_qa"].calls[-1]["question"] == query
    assert not tools["image_captioning"].calls
    assert agent.last_routing_diagnostics["source"] == "rules"


def test_english_sequence_keeps_color_choice_as_a_visual_qa_step():
    """The final color-choice clause survives a three-module auto route."""
    agent, tools = build_agent()
    agent._mllm_load_attempted = True

    query = (
        "First, describe this image; then locate the basketball court on the "
        "left side of the image; finally, determine whether this image is in "
        "color or grayscale?"
    )
    result = agent.process_detailed(query, {"image": "scene.png"})

    assert [step.tool_name for step in result.plan] == [
        "image_captioning",
        "visual_grounding",
        "visual_qa",
    ]
    assert tools["visual_qa"].calls[-1]["question"] == (
        "finally, determine whether this image is in color or grayscale"
    )
    assert agent.last_routing_diagnostics["source"] == "rules"


def test_auto_route_preserves_multiple_requests_for_the_same_counting_module():
    """Repeated use of one tool keeps independent inputs and task identities."""
    agent, tools = build_agent()

    result = agent.process_detailed(
        "图中有几架飞机？图中有几艘船？",
        {"image": "scene.png"},
    )

    assert [step.tool_name for step in result.plan] == [
        "object_counting",
        "object_counting",
    ]
    assert [call["object_type"] for call in tools["object_counting"].calls] == [
        "airplane",
        "ship",
    ]
    assert [step.task_id for step in result.plan] == [
        "object_counting_1",
        "object_counting_2",
    ]


def test_every_module_pair_can_be_composed_through_the_public_agent_seam():
    """Generic request decomposition covers all 28 unordered module pairs."""
    fragments = {
        "change_detection": "检测前后时相变化",
        "change_captioning": "描述前后时相发生的变化",
        "image_captioning": "描述这张图像",
        "visual_qa": "这张图像是彩色的吗",
        "visual_grounding": "定位右侧的篮球场",
        "object_counting": "统计图中飞机数量",
        "scene_classification": "进行场景分类",
        "semantic_segmentation": "进行语义分割",
    }
    module_names = list(fragments)
    agent, _ = build_agent()
    agent._mllm_load_attempted = True

    for left_index, left in enumerate(module_names):
        for right in module_names[left_index + 1:]:
            result = agent.process_detailed(
                f"{fragments[left]}；{fragments[right]}",
                {"image_t1": "before.png", "image_t2": "after.png"},
            )
            assert [step.tool_name for step in result.plan] == [left, right]


def test_mixed_route_uses_mllm_only_for_unmatched_atomic_requests(monkeypatch):
    """Known requests stay deterministic while ambiguous remainders are merged."""
    agent, _ = build_agent()
    agent._mllm_available = True
    mllm_queries = []

    def route_unmatched(query, images=None):
        mllm_queries.append(query)
        return {
            "tasks": [{
                "tool": "scene_classification",
                "inputs": {"image": "<from_user>"},
                "depends_on": [],
                "label": "土地利用判读",
            }],
            "query_type": "simple",
            "original_language": "zh",
        }

    monkeypatch.setattr(agent, "_mllm_parse_intent", route_unmatched)

    result = agent.process_detailed(
        "统计图中飞机数量；给这幅影像做土地利用判读",
        {"image": "scene.png"},
    )

    assert mllm_queries == ["给这幅影像做土地利用判读"]
    assert [step.tool_name for step in result.plan] == [
        "object_counting",
        "scene_classification",
    ]
    assert agent.last_routing_diagnostics["source"] == "rules+mllm"


def test_auto_route_supports_three_or_more_independent_remote_sensing_tasks():
    """The composite planner is not limited to a hard-coded module pair."""
    agent, _ = build_agent()

    result = agent.process_detailed(
        "请统计图中的飞机数量，并进行语义分割，再描述这张图像",
        {"image": "scene.png"},
    )

    assert [step.tool_name for step in result.plan] == [
        "object_counting",
        "semantic_segmentation",
        "image_captioning",
    ]
    assert len({step.task_id for step in result.plan}) == 3


def test_single_image_temporal_request_returns_a_clear_upload_requirement():
    """Temporal modules must never receive one image duplicated as a pair."""
    agent, tools = build_agent()

    result = agent.process_detailed(
        "请检测前后时相是否发生变化并描述变化内容",
        {"image": "scene.png"},
    )

    assert result.plan == []
    assert "需要上传两张前后时相影像" in result.response
    assert not tools["change_detection"].calls
    assert not tools["change_captioning"].calls


def test_invalid_temporal_steps_do_not_block_valid_single_image_requests():
    """A mixed plan runs valid tasks and reports excluded temporal tasks."""
    agent, tools = build_agent()

    result = agent.process_detailed(
        "检测前后时相变化并描述变化，同时统计图中的飞机数量",
        {"image": "scene.png"},
    )

    assert [step.tool_name for step in result.plan] == ["object_counting"]
    assert len(tools["object_counting"].calls) == 1
    assert not tools["change_detection"].calls
    assert not tools["change_captioning"].calls
    assert "需要上传两张前后时相影像" in result.response


def test_asset_arity_disambiguates_generic_change_presence_question():
    """A generic change question becomes temporal only with an image pair."""
    agent, _ = build_agent()

    temporal = agent.process_detailed(
        "是否发生了变化？",
        {"image_t1": "before.png", "image_t2": "after.png"},
    )
    single = agent.process_detailed(
        "是否发生了变化？",
        {"image": "scene.png"},
    )

    assert [step.tool_name for step in temporal.plan] == ["change_detection"]
    assert [step.tool_name for step in single.plan] == ["visual_qa"]


def test_common_auto_routes_are_deterministic_across_repeated_requests():
    """Common Chinese routing must not vary across repeated submissions."""
    agent, _ = build_agent()
    cases = [
        (
            "前后时相发生了哪些变化?",
            {"image_t1": "before.png", "image_t2": "after.png"},
            ["change_captioning"],
        ),
        (
            "前后时相是否发生了变化? 发生了哪些变化?",
            {"image_t1": "before.png", "image_t2": "after.png"},
            ["change_detection", "change_captioning"],
        ),
        ("进行语义分割", {"image": "scene.png"}, ["semantic_segmentation"]),
        ("这个图像是卫星拍出来的吗？", {"image": "scene.png"}, ["visual_qa"]),
    ]

    for _ in range(20):
        for query, images, expected in cases:
            result = agent.process_detailed(query, images)
            assert [step.tool_name for step in result.plan] == expected


def test_counting_has_priority_over_generic_visual_qa():
    agent, _ = build_agent()
    cases = {
        "图中有几艘船？": "zh",
        "How many ships are there?": "en",
    }
    for query, language in cases.items():
        intent = agent._parse_intent(query)
        assert intent["tasks"][0]["tool"] == "object_counting"
        assert intent["original_language"] == language


def test_new_remote_sensing_tasks_route_before_generic_qa_and_captioning():
    agent, _ = build_agent()
    cases = {
        "请判断这张遥感图像是什么场景": "scene_classification",
        "Classify the scene in this image": "scene_classification",
        "请对这张图进行逐像素地物分类": "semantic_segmentation",
        "Run semantic segmentation on the image": "semantic_segmentation",
    }
    for query, expected in cases.items():
        intent = agent._parse_intent(query)
        assert intent["tasks"][0]["tool"] == expected


def test_chinese_presence_question_routes_to_visual_qa():
    agent, _ = build_agent()
    for query in (
        "图中有飞机吗？",
        "这张图有没有机场？",
        "图像中是否存在桥梁？",
    ):
        intent = agent._parse_intent(query)
        task = intent["tasks"][0]
        assert task["tool"] == "visual_qa"
        assert task["inputs"]["question"] == query
        assert intent["original_language"] == "zh"


def test_general_chinese_image_question_routes_to_visual_qa_without_mllm():
    """A natural yes/no image question remains answerable in fallback mode."""
    agent, _ = build_agent()

    for query in (
        "这个图像是卫星拍出来的吗？",
        "这张图是卫星拍出来的吗？",
    ):
        result = agent.process_detailed(query, {"image": "scene.png"})
        assert [step.tool_name for step in result.plan] == ["visual_qa"]


def test_dataset_style_questions_use_specific_deterministic_routes():
    """Representative VRSBench/MME question forms avoid an MLLM cold path."""
    agent, _ = build_agent()
    agent._mllm_load_attempted = True
    cases = {
        "Is the image taken from a satellite?": "visual_qa",
        "What color are the large vehicles seen in the image?": "visual_qa",
        "Which vehicle is the largest in the image?": "visual_qa",
        "Why is this area suitable for a port?": "visual_qa",
        "How many small vehicles are visible in the image?": "object_counting",
        "穿灰色衣服的人准备做什么?": "visual_qa",
        "图中有几架飞机?": "object_counting",
    }

    for query, expected in cases.items():
        result = agent.process_detailed(query, {"image": "scene.png"})
        assert [step.tool_name for step in result.plan] == [expected]
        assert agent.last_routing_diagnostics["source"] == "rules"


def test_replay_of_captain_evaluation_queries_a_through_j():
    """The reported manual-evaluation prompts retain every requested task."""
    temporal = {"image_t1": "before.png", "image_t2": "after.png"}
    single = {"image": "scene.png"}
    cases = (
        (
            "Has there been any change in the past and present? "
            "What changes have happened?",
            temporal,
            ["change_detection", "change_captioning"],
        ),
        (
            "前后时相是否发生了变化? 发生了哪些变化?",
            temporal,
            ["change_detection", "change_captioning"],
        ),
        (
            "这张图像里面有几架飞机？并且将这张图像进行语义分割",
            single,
            ["object_counting", "semantic_segmentation"],
        ),
        (
            "这张图像中有几个篮球场？此外，定位出右侧的篮球场",
            single,
            ["object_counting", "visual_grounding"],
        ),
        ("定位出图像中位于左侧的篮球场", single, ["visual_grounding"]),
        ("图像中有几个篮球场？", single, ["object_counting"]),
        ("描述一下这张图像", single, ["image_captioning"]),
        (
            "这张图像是彩色的吗？这张图像是由卫星拍的吗？",
            single,
            ["visual_qa", "visual_qa"],
        ),
        (
            "这张图像是灰色的吗？这张图像是由卫星拍的吗？",
            single,
            ["visual_qa", "visual_qa"],
        ),
        ("将这张图像进行语义分割", single, ["semantic_segmentation"]),
    )
    agent, _ = build_agent()
    agent._mllm_load_attempted = True

    for query, images, expected in cases:
        result = agent.process_detailed(query, images)
        assert [step.tool_name for step in result.plan] == expected
        assert agent.last_routing_diagnostics["source"] == "rules"


def test_empty_mllm_plan_falls_back_to_rules(monkeypatch):
    agent, _ = build_agent()
    agent._mllm_available = True
    monkeypatch.setattr(
        agent,
        "_mllm_parse_intent",
        lambda query, images=None: {
            "tasks": [],
            "query_type": "simple",
            "original_language": "zh",
        },
    )

    intent = agent._parse_intent("图中有多少艘船？")
    assert intent["tasks"][0]["tool"] == "object_counting"


def test_empty_mllm_chat_plan_for_visual_query_falls_back_to_rules(monkeypatch):
    agent, _ = build_agent()
    agent._mllm_available = True
    monkeypatch.setattr(
        agent,
        "_mllm_parse_intent",
        lambda query, images=None: {
            "tasks": [],
            "query_type": "chat",
            "original_language": "en",
        },
    )

    intent = agent._parse_intent("Does the image contain any other objects?")

    assert intent["tasks"][0]["tool"] == "visual_qa"


def test_invalid_mllm_plan_falls_back_to_a_valid_rule_plan(monkeypatch):
    agent, _ = build_agent()
    agent._mllm_available = True
    monkeypatch.setattr(
        agent,
        "_mllm_parse_intent",
        lambda query, images=None: {
            "tasks": [{
                "task_id": "detect_changes",
                "tool": "change_detection",
                "inputs": {
                    "image_t1": "<from_user>",
                    "image_t2": "<from_user>",
                },
                "depends_on": ["detect_changes"],
            }],
            "query_type": "simple",
            "original_language": "en",
        },
    )

    result = agent.process_detailed(
        "Does the image contain any other visible objects?",
        {"image": "scene.png"},
    )

    assert [plan.tool_name for plan in result.plan] == ["visual_qa"]


def test_single_mllm_task_drops_meaningless_self_dependency(monkeypatch):
    """A recoverable model formatting error must not discard a valid task."""
    agent, _ = build_agent()
    agent._mllm_available = True
    outputs = iter([
        json.dumps({
            "tasks": [{
                "task_id": "detect_changes",
                "tool": "change_detection",
                "inputs": {
                    "image_t1": "<from_user>",
                    "image_t2": "<from_user>",
                },
                "depends_on": ["detect_changes"],
                "input_bindings": {},
            }],
            "query_type": "simple",
            "original_language": "en",
        }),
        "done",
    ])
    monkeypatch.setattr(agent, "_call_mllm_text", lambda messages: next(outputs))

    result = agent.process_detailed(
        "Inspect the supplied temporal pair",
        {"image_t1": "before.png", "image_t2": "after.png"},
    )

    assert [plan.tool_name for plan in result.plan] == ["change_detection"]
    assert result.plan[0].depends_on == []


def test_capability_chat_does_not_call_modules_even_when_mllm_available(monkeypatch):
    agent, tools = build_agent()
    agent._mllm_available = True

    def bad_mllm_plan(query, images=None):
        return {
            "tasks": [{
                "tool": "change_detection",
                "inputs": {
                    "image_t1": "<from_user>",
                    "image_t2": "<from_user>",
                },
            }],
            "query_type": "simple",
            "original_language": "zh",
        }

    monkeypatch.setattr(agent, "_mllm_parse_intent", bad_mllm_plan)

    result = agent.process_detailed("介绍一下你的能力")

    assert result.intent["query_type"] == "chat"
    assert result.plan == []
    assert "变化检测" in result.response
    assert all(not tool.calls for tool in tools.values())


def test_image_task_without_image_fails_before_module_call():
    agent, tools = build_agent()

    result = agent.process_detailed("图中有多少艘船？")

    assert result.plan == []
    assert "requires image input" in result.response
    assert not tools["object_counting"].calls


def test_two_temporal_images_map_by_alias_and_order():
    agent, _ = build_agent()
    intent = {
        "tasks": [{
            "tool": "change_detection",
            "inputs": {
                "image_t1": "<from_user>",
                "image_t2": "<from_user>",
            },
            "depends_on": [],
        }]
    }

    alias_plan = agent._decompose_task(
        intent, {"before": "before.png", "after": "after.png"}
    )
    assert alias_plan[0].inputs == {
        "image_t1": "before.png",
        "image_t2": "after.png",
    }

    ordered_plan = agent._decompose_task(
        intent, {"first_upload": "one.png", "second_upload": "two.png"}
    )
    assert ordered_plan[0].inputs == {
        "image_t1": "one.png",
        "image_t2": "two.png",
    }


def test_module_error_is_reported_as_failed_step():
    registry = ToolRegistry()
    registry.register(DummyTool(
        "broken",
        [],
        {
            "status": "error",
            "module": "broken",
            "module_version": "0.1.0",
            "inference_time_ms": 1.0,
            "error": "boom",
            "error_type": "RuntimeError",
        },
    ))
    agent = StarVisionAgent(registry, config={})

    steps = agent._execute_plan([TaskPlan("broken", {})])
    assert steps[0].status == "failed"
    assert steps[0].error == "boom"
    assert "boom" in agent._generate_response("test", steps)


def test_end_to_end_counting_passes_image_and_object_type():
    agent, tools = build_agent()
    response = agent.process("图中有多少艘船？", {"image": "ship.png"})

    assert tools["object_counting"].calls[-1]["image"] == "ship.png"
    assert tools["object_counting"].calls[-1]["object_type"] == "ship"
    assert "完成 1 项任务" in response


def test_external_system_prompt_is_loaded(tmp_path):
    prompt = tmp_path / "system.txt"
    prompt.write_text(
        "Custom orchestrator\n{module_list}",
        encoding="utf-8",
    )
    registry = ToolRegistry()
    registry.register(DummyTool("image_captioning", ["image"]))

    agent = StarVisionAgent(
        registry,
        config={
            "orchestrator": {
                "system_prompt_path": str(prompt),
            },
        },
    )

    rendered = agent.get_system_prompt()
    assert rendered.startswith("Custom orchestrator")
    assert "image_captioning" in rendered


def test_system_prompt_uses_compact_tool_cards_instead_of_full_schemas():
    """Routing context should scale with capabilities, not schema verbosity."""

    class VerboseDummyTool(DummyTool):
        def get_capability_description(self):
            return "full-schema:" + "X" * 100_000

    registry = ToolRegistry()
    registry.register(VerboseDummyTool("visual_qa", ["image", "question"]))
    agent = StarVisionAgent(registry, config={})

    rendered = agent.get_system_prompt()

    assert "visual_qa" in rendered
    assert "full-schema:" not in rendered
    assert len(rendered) < 10_000


def test_text_generation_reserves_context_for_bounded_output_tokens():
    """Long routing inputs are truncated before model generation."""

    class FakeTensor:
        shape = (1, 4)

        def to(self, device):
            return self

    class FakeGenerated:
        def __getitem__(self, key):
            return [3]

    class FakeProcessor:
        tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=1)

        def __init__(self):
            self.tokenize_kwargs = None

        def apply_chat_template(self, messages, **kwargs):
            return "rendered prompt"

        def __call__(self, **kwargs):
            self.tokenize_kwargs = kwargs
            return {"input_ids": FakeTensor()}

        def decode(self, output_ids, **kwargs):
            return "ok"

    class FakeModel:
        def __init__(self):
            self.generation_kwargs = None

        def parameters(self):
            return iter([SimpleNamespace(device="cpu")])

        def generate(self, **kwargs):
            self.generation_kwargs = kwargs
            return FakeGenerated()

    class FakeRuntime:
        def __init__(self):
            self.processor = FakeProcessor()
            self.model = FakeModel()

        @contextmanager
        def session(self):
            yield SimpleNamespace(
                processor=self.processor,
                model=self.model,
            )

    agent, _ = build_agent()
    runtime = FakeRuntime()
    agent.mllm_runtime = runtime
    agent.config["orchestrator"] = {
        "max_context_length": 100,
        "mllm_max_new_tokens": 40,
        "temperature": 0,
    }

    assert agent._call_mllm_text([
        {"role": "user", "content": "route this request"}
    ]) == "ok"

    assert runtime.processor.tokenize_kwargs["truncation"] is True
    assert runtime.processor.tokenize_kwargs["max_length"] == 60
    assert runtime.model.generation_kwargs["max_new_tokens"] == 40
    assert runtime.model.generation_kwargs["do_sample"] is False


def test_agent_does_not_keep_strong_shared_model_reference(
    monkeypatch,
    tmp_path,
):
    model_path = tmp_path / "model"
    model_path.mkdir()

    class FakeRuntime:
        model = object()
        processor = object()
        loaded_precision = "int4"

        def __init__(self):
            self.load_calls = 0

        def load(self):
            self.load_calls += 1
            return self

    runtime = FakeRuntime()
    monkeypatch.setattr(
        "orchestrator.src.agent.get_shared_mllm_runtime",
        lambda config: runtime,
    )

    registry = ToolRegistry()
    registry.register(DummyTool("visual_qa", ["image", "question"]))
    registry.register(DummyTool("semantic_segmentation", ["image"]))
    agent = StarVisionAgent(
        registry,
        config={
            "system": {"device": "cpu"},
            "orchestrator": {
                "mllm_model": str(model_path),
                "mllm_precision": "int4",
                "mllm_local_files_only": True,
            },
        },
    )

    assert runtime.load_calls == 0
    assert agent.mllm_runtime is None
    deterministic = agent.process_detailed(
        "进行语义分割",
        {"image": "scene.png"},
    )
    assert [step.tool_name for step in deterministic.plan] == [
        "semantic_segmentation"
    ]
    assert runtime.load_calls == 0
    monkeypatch.setattr(
        agent,
        "_mllm_parse_intent",
        lambda query, images=None: {
            "tasks": [{
                "tool": "visual_qa",
                "inputs": {
                    "image": "<from_user>",
                    "question": query,
                },
            }],
            "query_type": "simple",
            "original_language": "en",
        },
    )

    result = agent.process_detailed(
        "Inspect the supplied content",
        {"image": "scene.png"},
    )

    assert [step.tool_name for step in result.plan] == ["visual_qa"]
    assert runtime.load_calls == 1
    assert agent.mllm_runtime is runtime
    assert agent.mllm is None
    assert agent.mllm_processor is None
