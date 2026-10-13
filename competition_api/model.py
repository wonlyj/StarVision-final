"""Real StarVision weights behind a competition-specific constrained prompt."""

from __future__ import annotations

import math
import logging
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from competition_api.protocol import APIError, PredictRequest, normalize_answer
from competition_api.inference import grounding_expression, region_from_caption, text_inference_plan
from competition_api.diagnostics import capture_inference
from competition_api.grounding import crop_expression, image_region, map_window_box, search_window
from competition_api.focus import accept_area_context, accept_local_recovery, accept_refinement, context_window, focus_plan, object_window, quadrant_window, region_consistent, same_target_neighborhood
from competition_api.stability import aligned_window, stable_refinement, supported_candidate


logger = logging.getLogger(__name__)


def allowed_answer_tokens(tokenizer, values, prompt_length, eos_token_ids):
    """Constrain discrete answers during inference, rather than guessing later."""
    sequences = [tokenizer.encode(value, add_special_tokens=False) for value in values]
    if any(not sequence for sequence in sequences):
        raise APIError(400, "unsupported_allowed_value")
    endings = [eos_token_ids] if isinstance(eos_token_ids, int) else list(eos_token_ids)
    if not endings:
        raise RuntimeError("Missing model end-of-answer token")

    def next_tokens(_batch_id, token_ids):
        prefix = token_ids[prompt_length:].tolist()
        allowed = set()
        for sequence in sequences:
            if sequence[:len(prefix)] == prefix:
                if len(sequence) == len(prefix):
                    allowed.update(endings)
                else:
                    allowed.add(sequence[len(prefix)])
        if not allowed:
            raise RuntimeError("Constrained decoder produced an invalid prefix")
        return sorted(allowed)

    return next_tokens, max(len(sequence) for sequence in sequences) + 1


class StarVisionPredictor:
    """One base, two trained adapters, and the trained grounding head."""

    def __init__(self, config_path: Path):
        import torch
        from configs.loader import build_module_configs, load_config
        from modules.visual_grounding.src.module import VisualGroundingModule
        from shared.mllm_runtime import get_shared_mllm_runtime

        self.ready = False
        self.config = load_config(str(config_path))
        self.options = self.config.get("competition", {})
        module_configs = build_module_configs(self.config)
        self.device = self.config["system"]["device"]
        if not self.device.startswith("cuda") or not torch.cuda.is_available():
            raise RuntimeError("Real competition inference requires working NVIDIA CUDA")
        for name in ("visual_qa", "change_captioning", "visual_grounding"):
            if module_configs[name].get("mock_mode") or not module_configs[name].get("enabled", True):
                raise RuntimeError("Competition inference requires enabled real modules")
        self.runtime = get_shared_mllm_runtime(self.config)
        try:
            self.runtime.load()
            self.handles = {
                name: self.runtime.handle(name, module_configs[name]["adapter_path"])
                for name in ("visual_qa", "change_captioning")
            }
            self.grounder = VisualGroundingModule(module_configs["visual_grounding"])
            self._warmup()
        except Exception:
            self.close()
            raise
        self.ready = True

    def _generate(self, prompt: str, paths: list[Path], adapter_name: str, max_tokens: int, allowed_values=None) -> str:
        import torch
        from PIL import Image
        from shared.generation import prepare_generation_inputs

        images = []
        try:
            max_pixels = int(self.options.get("max_image_pixels", 802816))
            for path in paths:
                with Image.open(path) as source:
                    image = source.convert("RGB")
                if image.width * image.height > max_pixels:
                    scale = math.sqrt(max_pixels / (image.width * image.height))
                    image.thumbnail((max(1, int(image.width * scale)), max(1, int(image.height * scale))))
                images.append(image)
            with self.handles[adapter_name].session() as session:
                messages = [
                    {"role": "system", "content": "Answer the remote-sensing question in the requested format only. Do not explain."},
                    {"role": "user", "content": [
                        *({"type": "image", "image": image} for image in images),
                        {"type": "text", "text": prompt},
                    ]},
                ]
                text = session.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = dict(session.processor(text=[text], images=images, return_tensors="pt"))
                prepared = prepare_generation_inputs(inputs, model=session.model, fallback_device=self.device)
                prompt_length = inputs["input_ids"].shape[-1]
                decoding = {}
                if allowed_values:
                    eos = session.model.generation_config.eos_token_id
                    if eos is None:
                        eos = session.processor.tokenizer.eos_token_id
                    constraint, length = allowed_answer_tokens(session.processor.tokenizer, allowed_values, prompt_length, eos)
                    decoding["prefix_allowed_tokens_fn"] = constraint
                    max_tokens = max(max_tokens, length)
                with torch.inference_mode():
                    outputs = session.model.generate(**prepared, **decoding, do_sample=False, max_new_tokens=max_tokens, use_cache=True)
                return session.processor.decode(outputs[0, prompt_length:], skip_special_tokens=True).strip()
        finally:
            for image in images:
                image.close()

    def _ground(self, path: Path, question: str):
        # Skip the visual-system postprocessor: it renders a Base64 overlay that
        # the evaluator does not need. The head returns normalized geometry;
        # predict() always converts it to the original request's pixel dimensions.
        from PIL import Image, ImageOps
        from modules.visual_grounding.src.model import tokenize_text

        limit = self.grounder._active_model_config()["max_text_tokens"]
        plan = focus_plan(question, limit, getattr(self.grounder, "text_vocabulary", None))
        original_expression = plan.original
        expression = plan.primary
        max_side = max(1, math.isqrt(int(getattr(self, "options", {}).get("max_image_pixels", 802816))))
        with ExitStack() as stack:
            source = stack.enter_context(Image.open(path))
            original_size = source.size
            temporary = None
            if max(original_size) > max_side:
                temporary = Path(stack.enter_context(TemporaryDirectory(prefix="starvision-grounding-")))

            def run_view(name, window, text):
                model_path = path
                if temporary is not None:
                    with ImageOps.exif_transpose(source).convert("RGB") as image:
                        with (image.copy() if name == "whole" else image.crop(window)) as view:
                            view.thumbnail((max_side, max_side))
                            model_path = temporary / (name + ".png")
                            view.save(model_path)
                processed = self.grounder.preprocess({"image":str(model_path), "referring_expression":text})
                prediction = self.grounder.infer(processed)
                # The frame really changes for a crop, so restore both scale and
                # offset before comparing/returning normalized whole-image boxes.
                try:
                    bbox = map_window_box(prediction["bbox"], window, original_size)
                except ValueError:
                    raise APIError(502, "invalid_model_answer") from None
                confidence = float(prediction.get("iou_confidence", 0))
                if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                    confidence = 0
                words = tokenize_text(processed["referring_expression"])
                vocabulary = getattr(self.grounder, "text_vocabulary", None)
                return {"view":name, "window":list(window), "bbox_normalized":bbox,
                        "model_iou_confidence":confidence, "model_image_size":list(processed["original_size"]),
                        "expression":processed["referring_expression"], "token_count":len(words), "token_limit":limit,
                        "unknown_count":sum(word not in vocabulary for word in words[:limit]) if vocabulary else 0,
                        "unknown_tokens":sorted(set(word for word in words[:limit] if vocabulary and word not in vocabulary)),
                        "effective_tokens":words[:limit],
                        "encoded_tokens":[word if not vocabulary or word in vocabulary else "<unk>" for word in words[:limit]],
                        "truncated":len(words)>limit}

            whole = run_view("whole", (0,0,*original_size), expression)
            views = [whole]

            def corroborated_view(name, window, text, coarse, accept, steps, boundary=None):
                candidates = [run_view(name, window, text)]
                # Only these sensitive branches retry. Already accepted object
                # refinements retain their input; globally snapping every crop
                # can move the head to a neighboring instance.
                seen = {tuple(window)}
                for step in steps:
                    aligned = aligned_window(window, original_size, step, boundary)
                    if aligned in seen:
                        continue
                    seen.add(aligned)
                    candidate = run_view(name + "_aligned" + str(step), aligned, text)
                    candidates.append(candidate)
                views.extend(candidates)
                chosen = supported_candidate(coarse, candidates, region, accept)
                for candidate in candidates:
                    candidate["crop_corroborated"] = candidate is chosen
                return chosen

            selected = whole
            region = plan.region
            # A direction must refer to the whole image; object-relative positions
            # and EXIF-oriented images do not authorize a new crop.
            if region and max(original_size) > 2 * max_side and source.getexif().get(274) in (None,1):
                local = run_view("region", search_window(region, original_size), crop_expression(expression))
                views.append(local)
                if local["model_iou_confidence"] > whole["model_iou_confidence"] + .1 and (
                    plan.target_kind == "area" or not region_consistent(whole["bbox_normalized"],region)
                    or same_target_neighborhood(whole["bbox_normalized"],local["bbox_normalized"])):
                    selected = local
            selection_reason = "baseline"
            can_crop = max(original_size) > 2 * max_side and source.getexif().get(274) in (None,1)
            if can_crop and region and plan.target_kind:
                restored_original = False
                if plan.target_kind != "area" and original_expression != expression:
                    original = run_view("original", (0,0,*original_size), original_expression)
                    views.append(original)
                    lost_building_subject = plan.target_kind == "building" and "building" not in expression.lower().split()
                    if region_consistent(original["bbox_normalized"],region) and (
                        not region_consistent(selected["bbox_normalized"],region) or lost_building_subject):
                        selected = original
                        restored_original = True
                        selection_reason = "original_target_in_requested_region"
                # Spatial contradictions are rejected before confidence ranking.
                # Do not discard explicit corner descriptors when scanning that
                # corner: the same head still needs appearance plus position.
                if not region_consistent(selected["bbox_normalized"],region) or (
                    plan.target_kind != "area" and not restored_original and selected["model_iou_confidence"] < .25):
                    constrained = run_view("quadrant", quadrant_window(region,original_size), expression)
                    views.append(constrained)
                    if not region_consistent(selected["bbox_normalized"],region) or (
                        constrained["model_iou_confidence"] > selected["model_iou_confidence"]
                        and same_target_neighborhood(selected["bbox_normalized"],constrained["bbox_normalized"])):
                        selected = constrained
                        selection_reason = "explicit_region_search"
                if plan.target_kind != "area":
                    fine = run_view("object",object_window(selected["bbox_normalized"],original_size),plan.local)
                    views.append(fine)
                    if stable_refinement(selected,fine,region):
                        selected = fine
                        selection_reason = "same_head_object_refinement"
                if plan.target_kind == "area":
                    context = corroborated_view("area_context",context_window(selected["bbox_normalized"],original_size,.25),
                                                plan.local,selected,accept_area_context,(8,16,32))
                    if context is not None:
                        selected = context
                        selection_reason = "same_head_area_context"
                elif plan.target_kind == "small_object" and selected["model_iou_confidence"] < .15:
                    # A failed whole view cannot define a trustworthy object crop.
                    # Retry the requested region using only its local target text,
                    # then include enough real context to locate a small instance.
                    boundary = quadrant_window(region,original_size)
                    recovery = run_view("local_search",boundary,plan.local)
                    views.append(recovery)
                    detail = corroborated_view("local_detail",context_window(recovery["bbox_normalized"],original_size,.6,boundary),
                                               plan.local,recovery,accept_local_recovery,(8,16),boundary)
                    if detail is not None:
                        selected = detail
                        selection_reason = "same_head_low_confidence_recovery"
                        recovered_object = run_view("recovery_object",context_window(detail["bbox_normalized"],original_size,.25),plan.local)
                        views.append(recovered_object)
                        if stable_refinement(detail,recovered_object,region,confirmed=True):
                            selected = recovered_object
                            selection_reason = "same_head_recovered_object_refinement"
            self._grounding_diagnostic = {**selected,
                "original_expression":original_expression, "whole_expression":expression,
                "context_compacted":expression != original_expression,
                "original_image_size":list(original_size), "selected_view":selected["view"],
                "absolute_region":region, "views":views, "crop_confidence_margin":.1,
                "target_kind":plan.target_kind, "local_target_expression":plan.local,
                "selection_reason":selection_reason, "focus_policy":"region-object-context-stable-v3",
                "crop_stability_policy":"aligned-supported-v1", "crop_support_iou":.6,
            }
            unknown = selected["unknown_count"]
            words = tokenize_text(selected["expression"])
            if len(words) > limit or unknown:
                # Only counts: do not record organizer questions, image paths or keys.
                logger.warning("grounding_input tokens=%d limit=%d unknown=%d truncated=%s", len(words), limit, unknown, len(words) > limit)
            return selected["bbox_normalized"]

    def _warmup(self):
        from PIL import Image

        with TemporaryDirectory(prefix="starvision-eval-warmup-") as temporary:
            path = Path(temporary) / "synthetic.png"
            with Image.new("RGB", (256, 256), "gray") as image:
                image.save(path)
            for adapter, paths in (("visual_qa", [path]), ("change_captioning", [path, path])):
                self._generate("Describe this synthetic image briefly.", paths, adapter, 4)
            bbox = self._ground(path, "The object in the center of the image")
            if len(bbox) != 4 or not all(math.isfinite(float(v)) for v in bbox):
                raise RuntimeError("Grounding warmup returned invalid geometry")

    def predict(self, request: PredictRequest, paths: list[Path]):
        from PIL import Image

        grounding = None
        change_region = None
        self._change_region_diagnostic = None
        if request.answer_type == "bbox":
            with Image.open(paths[0]) as image:
                if image.size != (request.image_width, request.image_height):
                    raise APIError(422, "image_dimensions_mismatch")
            self._grounding_diagnostic = None
            bbox = self._ground(paths[0], request.question)
            grounding = self._grounding_diagnostic
            if len(bbox) != 4 or not all(math.isfinite(float(v)) and 0 <= float(v) <= 1 for v in bbox):
                raise APIError(502, "invalid_model_answer")
            raw = [float(v) * (request.image_width if i % 2 == 0 else request.image_height) for i, v in enumerate(bbox)]
            module = "visual_grounding"
        else:
            adapter = "change_captioning" if len(paths) == 2 else "visual_qa"
            tokens = 64 if request.response_constraint.type == "short_text" else 32
            plan = text_inference_plan(request)
            raw = None
            if plan.caption_prompt:
                caption = self._generate(plan.caption_prompt, paths, adapter, 128, None)
                raw = region_from_caption(caption, plan.allowed_values)
                change_region = {"caption": caption, "derived_label": raw, "used_fallback": raw is None}
                self._change_region_diagnostic = change_region
                if raw is None and plan.position_prompt:
                    position_caption = self._generate(plan.position_prompt, paths, adapter, 128, None)
                    raw = region_from_caption(position_caption, plan.allowed_values)
                    change_region.update(position_caption=position_caption, position_label=raw,
                                         used_position_refinement=True, used_fallback=raw is None)
            if raw is None:
                raw = self._generate(plan.prompt, paths, adapter, tokens, plan.allowed_values)
            module = adapter
        answer = normalize_answer(raw, request)
        capture_inference(request, answer, module, grounding, change_region)
        return answer

    def close(self):
        self.ready = False
        for handle in getattr(self, "handles", {}).values():
            handle.close()
        if hasattr(self, "grounder"):
            self.grounder.model = None
            self.grounder.vision_encoder = None
        if hasattr(self, "runtime"):
            self.runtime.unload()
