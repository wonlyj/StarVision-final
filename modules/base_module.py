"""
星瀚智算 - 模块基类

此文件定义了所有遥感任务模块的统一接口契约。
任何模块都必须继承 BaseModule 并实现所有抽象方法。

⚠️ 修改此文件需要全体队员讨论并同意。
   版本变更必须遵循语义化版本规范 (SemVer)。

作者: 队员A（架构负责人）
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List
import time
import json
import logging

logger = logging.getLogger(__name__)

__version__ = "1.0.0"


class BaseModule(ABC):
    """
    所有遥感任务模块的抽象基类。

    子类必须定义的类属性:
      - module_name: str       模块唯一标识符
      - description: str       模块功能描述
      - version: str           语义化版本号
      - input_schema: Dict     输入 JSON Schema
      - output_schema: Dict    输出 JSON Schema
      - supported_datasets: List[str]  训练数据集
      - weight_files: Dict[str, str]   权重文件映射

    子类必须实现的方法:
      - _load_model()          加载模型权重
      - preprocess(inputs)      输入预处理
      - infer(processed)        核心推理
      - postprocess(raw, inputs) 输出后处理
    """

    # ═══════════════════════════════════════════════
    # 子类必须覆写的类属性
    # ═══════════════════════════════════════════════

    module_name: str = "base_module"
    """模块唯一标识符，全小写，下划线分隔，如 'change_detection'"""

    description: str = ""
    """模块功能的一句话描述。会被 MLLM 调度中心读取以理解模块用途。"""

    version: str = "0.1.0"
    """语义化版本号 (SemVer): MAJOR.MINOR.PATCH"""

    input_schema: Dict[str, Any] = {}
    """
    输入 JSON Schema (JSON Schema Draft-07 格式)。

    必须定义:
      - type: "object"
      - required: [...]   列出所有必填字段
      - properties: {...}  每个字段的类型和描述
    """

    output_schema: Dict[str, Any] = {}
    """
    输出 JSON Schema (JSON Schema Draft-07 格式)。

    除模块特有字段外，所有模块的输出必须包含:
      - status: "success" | "error"
      - module: self.module_name
      - module_version: self.version
      - inference_time_ms: float
    """

    supported_datasets: List[str] = []
    """本模块训练所使用的数据集列表，如 ['LEVIR-MCI']"""

    weight_files: Dict[str, str] = {}
    """模块所需的权重文件映射，如 {'detector': 'weights/detector.pth'}"""

    # ═══════════════════════════════════════════════
    # 初始化
    # ═══════════════════════════════════════════════

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.device = self.config.get("device", "cuda:0")
        self.precision = self.config.get("precision", "fp16")
        logger.info(f"[{self.module_name}] Initializing v{self.version}...")
        self.model = self._load_model()
        logger.info(f"[{self.module_name}] Ready.")

    # ═══════════════════════════════════════════════
    # 子类必须实现的抽象方法
    # ═══════════════════════════════════════════════

    @abstractmethod
    def _load_model(self):
        """加载模型权重到 self.device。返回模型对象。"""
        ...

    @abstractmethod
    def preprocess(self, inputs: Dict[str, Any]) -> Any:
        """
        预处理：将原始输入转换为模型可接受的张量格式。

        Args:
            inputs: 原始输入字典（符合 input_schema）

        Returns:
            模型输入张量或张量字典
        """
        ...

    @abstractmethod
    def infer(self, processed_inputs: Any) -> Any:
        """
        核心推理：模型前向传播。不含预处理/后处理。

        Args:
            processed_inputs: preprocess() 的输出

        Returns:
            模型原始输出（logits, boxes, embeddings等）
        """
        ...

    @abstractmethod
    def postprocess(self, raw_outputs: Any, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        后处理：将模型原始输出转换为符合 output_schema 的字典。

        Args:
            raw_outputs: infer() 的输出
            inputs: 原始输入（可能需要用于坐标还原等）

        Returns:
            符合 output_schema 的标准化输出字典
        """
        ...

    # ═══════════════════════════════════════════════
    # 统一调用入口（子类不应覆写）
    # ═══════════════════════════════════════════════

    def __call__(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        统一调用入口。

        此方法提供:
          - 输入验证
          - 耗时统计
          - 异常捕获和标准化错误输出

        子类不应覆写此方法。
        """
        start_time = time.time()

        # 1. 输入验证
        self._validate_inputs(inputs)

        try:
            # 2. 预处理 → 推理 → 后处理
            processed = self.preprocess(inputs)
            raw_outputs = self.infer(processed)
            result = self.postprocess(raw_outputs, inputs)

            # 3. 注入元信息
            result["status"] = "success"
            result["module"] = self.module_name
            result["module_version"] = self.version
            result["inference_time_ms"] = round(
                (time.time() - start_time) * 1000, 2
            )

            logger.info(
                f"[{self.module_name}] Done in {result['inference_time_ms']}ms"
            )
            return result

        except Exception as e:
            logger.error(f"[{self.module_name}] {type(e).__name__}: {e}")
            return {
                "status": "error",
                "module": self.module_name,
                "module_version": self.version,
                "error": str(e),
                "error_type": type(e).__name__,
                "inference_time_ms": round(
                    (time.time() - start_time) * 1000, 2
                ),
            }

    # ═══════════════════════════════════════════════
    # 辅助方法
    # ═══════════════════════════════════════════════

    def _validate_inputs(self, inputs: Dict[str, Any]) -> None:
        """验证输入是否符合 input_schema 的 required 字段"""
        required = self.input_schema.get("required", [])
        for field in required:
            if field not in inputs:
                raise ValueError(
                    f"[{self.module_name}] Missing required input: '{field}'. "
                    f"Required: {required}"
                )

    def get_capability_description(self) -> str:
        """返回供 MLLM 调度中心阅读的模块能力描述"""
        return json.dumps({
            "tool_name": self.module_name,
            "version": self.version,
            "description": self.description,
            "input_schema": self.input_schema,
            "output_schema": self.output_schema,
            "supported_datasets": self.supported_datasets,
        }, indent=2, ensure_ascii=False)
