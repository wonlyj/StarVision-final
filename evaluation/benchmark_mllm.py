"""Measure cold load, TTFT, token counts and decoding throughput for MLLM tasks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics
import threading
import time
from typing import Any

from transformers import TextIteratorStreamer

from evaluation.inference import _resolve_inputs, default_config, load_module
from evaluation.io import load_jsonl, write_json
from evaluation.resources import ResourceSampler, environment_snapshot, latency_summary
from shared.generation import prepare_generation_inputs


TASKS = ("change_captioning", "image_captioning", "visual_qa")


class FirstTokenTextIteratorStreamer(TextIteratorStreamer):
    """Capture the first generated token before text-chunk buffering."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.first_generated_token_at: float | None = None

    def put(self, value: Any) -> None:
        prompt_only = bool(self.skip_prompt and self.next_tokens_are_prompt)
        if not prompt_only and self.first_generated_token_at is None:
            self.first_generated_token_at = time.perf_counter()
        super().put(value)


def _stream_one(module: Any, inputs: dict[str, Any]) -> dict[str, Any]:
    request_started = time.perf_counter()
    processed = module.preprocess(inputs)
    preprocess_ms = (time.perf_counter() - request_started) * 1000
    handle = module.model
    processor = handle.processor
    tokenizer = getattr(processor, "tokenizer", processor)
    model_inputs = dict(processed["model_inputs"])
    max_tokens = int(module.config.get("max_answer_length", module.config.get("max_caption_length", 150)))
    model_inputs.setdefault("max_new_tokens", max_tokens)
    streamer = FirstTokenTextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )
    error: list[BaseException] = []
    chunks: list[str] = []
    with handle.session() as session:
        kwargs = prepare_generation_inputs(model_inputs, model=session.model, fallback_device=module.device)
        kwargs["streamer"] = streamer

        def generate() -> None:
            try:
                session.model.generate(**kwargs)
            except BaseException as exc:  # propagated after iterator termination
                error.append(exc)
                try:
                    streamer.on_finalized_text("", stream_end=True)
                except Exception:
                    pass

        start = time.perf_counter()
        thread = threading.Thread(target=generate, daemon=True)
        thread.start()
        for text in streamer:
            chunks.append(text)
        thread.join()
        end = time.perf_counter()
    if error:
        raise error[0]
    generated_text = "".join(chunks)
    output_tokens = len(tokenizer.encode(generated_text, add_special_tokens=False))
    input_tokens = processed.get("input_token_count")
    if input_tokens is None:
        input_ids = model_inputs.get("input_ids")
        input_tokens = int(input_ids.numel()) if hasattr(input_ids, "numel") else 0
    prompt = processed.get("prompt", model_inputs.get("prompt"))
    first_token_at = streamer.first_generated_token_at
    generation_ttft_ms = (
        None if first_token_at is None else (first_token_at - start) * 1000
    )
    request_ttft_ms = (
        None if first_token_at is None else (first_token_at - request_started) * 1000
    )
    decode_tokens = max(output_tokens - 1, 0)
    decoding_seconds = (
        None
        if first_token_at is None or decode_tokens == 0
        else max(end - first_token_at, 1e-9)
    )
    return {
        "preprocess_ms": round(preprocess_ms, 4),
        "generation_ms": round((end - start) * 1000, 4),
        "end_to_end_ms": round((end - request_started) * 1000, 4),
        "ttft_ms": None if request_ttft_ms is None else round(request_ttft_ms, 4),
        "generation_ttft_ms": (
            None if generation_ttft_ms is None else round(generation_ttft_ms, 4)
        ),
        "input_tokens": int(input_tokens),
        "output_tokens": output_tokens,
        "decode_tokens": decode_tokens,
        "decode_seconds": None if decoding_seconds is None else round(decoding_seconds, 6),
        "output_tokens_per_second": (
            None
            if decoding_seconds is None
            else round(decode_tokens / decoding_seconds, 4)
        ),
        "prompt": str(prompt) if prompt is not None else None,
        "generated_text": generated_text,
    }


def summarize_generation_efficiency(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate TTFT and decode speed without inflating single-token outputs."""
    ttft = [float(row["ttft_ms"]) for row in samples if row.get("ttft_ms") is not None]
    per_sample_throughput = [
        float(row["output_tokens_per_second"])
        for row in samples
        if row.get("output_tokens_per_second") is not None
    ]
    total_decode_tokens = sum(int(row.get("decode_tokens", 0)) for row in samples)
    total_decode_seconds = sum(float(row.get("decode_seconds") or 0.0) for row in samples)
    applicable = total_decode_tokens > 0 and total_decode_seconds > 0
    return {
        "ttft": latency_summary(ttft),
        "generation_ttft": latency_summary([
            float(row["generation_ttft_ms"])
            for row in samples
            if row.get("generation_ttft_ms") is not None
        ]),
        "end_to_end": latency_summary([
            float(row.get("end_to_end_ms", row.get("end_to_end_generation_ms")))
            for row in samples
            if row.get("end_to_end_ms") is not None
            or row.get("end_to_end_generation_ms") is not None
        ]),
        "decode_throughput_applicable": applicable,
        "decode_throughput_reason": (
            None
            if applicable
            else "single-token outputs do not have a decoding interval"
        ),
        "aggregate_output_tokens_per_second": (
            round(total_decode_tokens / total_decode_seconds, 4)
            if applicable
            else None
        ),
        "mean_per_sample_output_tokens_per_second": (
            round(statistics.fmean(per_sample_throughput), 4)
            if per_sample_throughput
            else None
        ),
        "total_input_tokens": sum(int(row["input_tokens"]) for row in samples),
        "total_output_tokens": sum(int(row["output_tokens"]) for row in samples),
        "total_decode_tokens": total_decode_tokens,
        "total_decode_seconds": round(total_decode_seconds, 6),
    }


def _measure_row(module: Any, row: dict[str, Any], root: Path) -> dict[str, Any]:
    original_inputs = dict(row["inputs"])
    return {
        "id": row["id"],
        "inputs": original_inputs,
        **_stream_one(module, _resolve_inputs(original_inputs, root)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", default="fp16")
    parser.add_argument("--config")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--warmup-samples", type=int, default=3)
    parser.add_argument("--sample-seed", type=int, default=3407)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = default_config(args.task, root, args.device, args.precision)
    if args.config:
        override = json.loads(Path(args.config).read_text(encoding="utf-8"))
        config.update(override)
    rows = load_jsonl(args.manifest)
    if not rows:
        raise ValueError("benchmark manifest is empty")
    samples: list[dict[str, Any]] = []
    device_index = int(str(args.device).split(":")[-1]) if "cuda" in args.device else 0
    with ResourceSampler(device_index=device_index) as sampler:
        init_started = time.perf_counter()
        module = load_module(args.task, config)
        module_init_ms = (time.perf_counter() - init_started) * 1000
        cursor = 0
        cold_sample = _measure_row(module, rows[cursor], root)
        cursor += 1
        warmup_count = min(max(0, args.warmup_samples), max(0, len(rows) - cursor))
        warmup_samples = [
            _measure_row(module, row, root)
            for row in rows[cursor: cursor + warmup_count]
        ]
        cursor += warmup_count
        measured_rows = rows[cursor:]
        if args.max_samples is not None and len(measured_rows) > max(0, args.max_samples):
            sample_count = max(0, args.max_samples)
            indexes = sorted(
                random.Random(args.sample_seed).sample(range(len(measured_rows)), sample_count)
            )
            measured_rows = [measured_rows[index] for index in indexes]
        samples = [_measure_row(module, row, root) for row in measured_rows]
    efficiency = summarize_generation_efficiency(samples)
    payload = {
        "schema_version": "starvision-mllm-benchmark/v2",
        "task": args.task,
        "module_initialization_ms": round(module_init_ms, 4),
        "cold_first_sample_total_ms": round(
            module_init_ms
            + cold_sample["end_to_end_ms"],
            4,
        ),
        "cold_sample": cold_sample,
        "warmup_sample_count": len(warmup_samples),
        "warmup": {
            "ttft": latency_summary([
                float(row["ttft_ms"])
                for row in warmup_samples
                if row.get("ttft_ms") is not None
            ]),
            "end_to_end": latency_summary([
                float(row["end_to_end_ms"])
                for row in warmup_samples
            ]),
        },
        "note": (
            "Cold-start and warmup samples are excluded from reported warm statistics. "
            "Reported TTFT starts before preprocessing; generation_ttft starts at model.generate. "
            "Both stop at the first generated token before text decoding buffers it."
        ),
        "sample_count": len(samples),
        "sample_seed": args.sample_seed,
        "recommended_minimum_measured_samples": 30,
        "stable_statistics_eligible": len(samples) >= 30,
        **efficiency,
        "resources": sampler.summary(),
        "environment": environment_snapshot(),
        "samples": samples,
    }
    write_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
