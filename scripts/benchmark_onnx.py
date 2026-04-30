#!/usr/bin/env python3
"""Benchmark the camera-free ONNX detection pipeline with synthetic frames."""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from detect_image_onnx import choose_providers, postprocess_detections, preprocess_image


@dataclass(frozen=True)
class TimingSample:
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float


def now_ms() -> float:
    return time.perf_counter() * 1000.0


def make_synthetic_frame(width: int, height: int, mode: str) -> np.ndarray:
    if mode == "zeros":
        return np.zeros((height, width, 3), dtype=np.uint8)
    if mode == "random":
        rng = np.random.default_rng(2026)
        return rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    if mode == "gradient":
        x = np.linspace(0, 255, width, dtype=np.uint8)
        y = np.linspace(0, 255, height, dtype=np.uint8)
        xx = np.tile(x, (height, 1))
        yy = np.tile(y[:, np.newaxis], (1, width))
        return np.stack([xx, yy, ((xx.astype(np.uint16) + yy.astype(np.uint16)) // 2).astype(np.uint8)], axis=2)
    raise ValueError(f"unsupported synthetic mode: {mode}")


def summarize_timings(samples: list[TimingSample]) -> dict[str, float]:
    if not samples:
        raise ValueError("cannot summarize empty timing samples")

    def avg(values: list[float]) -> float:
        return statistics.fmean(values)

    total_avg = avg([sample.total_ms for sample in samples])
    return {
        "preprocess_avg_ms": avg([sample.preprocess_ms for sample in samples]),
        "inference_avg_ms": avg([sample.inference_ms for sample in samples]),
        "postprocess_avg_ms": avg([sample.postprocess_ms for sample in samples]),
        "total_avg_ms": total_avg,
        "total_measured_ms": sum(sample.total_ms for sample in samples),
        "fps": 1000.0 / total_avg if total_avg > 0 else 0.0,
    }


def run_once(session: ort.InferenceSession, input_name: str, frame: np.ndarray, input_size: int) -> TimingSample:
    total_start = now_ms()

    start = now_ms()
    tensor, meta = preprocess_image(frame, input_size)
    preprocess_ms = now_ms() - start

    start = now_ms()
    output = session.run(None, {input_name: tensor})[0]
    inference_ms = now_ms() - start

    start = now_ms()
    postprocess_detections(output, meta, conf_threshold=0.45, iou_threshold=0.5)
    postprocess_ms = now_ms() - start

    total_ms = now_ms() - total_start
    return TimingSample(
        preprocess_ms=preprocess_ms,
        inference_ms=inference_ms,
        postprocess_ms=postprocess_ms,
        total_ms=total_ms,
    )


def print_summary(summary: dict[str, float], providers: list[str], runs: int, warmup: int) -> None:
    print(f"providers: {providers}")
    print(f"warmup: {warmup}")
    print(f"runs: {runs}")
    print(f"preprocess avg: {summary['preprocess_avg_ms']:.3f} ms")
    print(f"inference  avg: {summary['inference_avg_ms']:.3f} ms")
    print(f"postprocess avg: {summary['postprocess_avg_ms']:.3f} ms")
    print(f"total      avg: {summary['total_avg_ms']:.3f} ms")
    print(f"total measured: {summary['total_measured_ms']:.3f} ms")
    print(f"fps: {summary['fps']:.2f}")


def run_benchmark(args: argparse.Namespace) -> int:
    providers = choose_providers(args.cuda)
    session = ort.InferenceSession(str(args.model), providers=providers)
    input_name = session.get_inputs()[0].name
    frame = make_synthetic_frame(args.width, args.height, args.synthetic)

    for _ in range(args.warmup):
        run_once(session, input_name, frame, args.input_size)

    samples = [run_once(session, input_name, frame, args.input_size) for _ in range(args.runs)]
    summary = summarize_timings(samples)
    print_summary(summary, session.get_providers(), args.runs, args.warmup)
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("model/best.onnx"), help="ONNX model path")
    parser.add_argument("--runs", type=int, default=100, help="measured iterations")
    parser.add_argument("--warmup", type=int, default=10, help="warmup iterations")
    parser.add_argument("--width", type=int, default=640, help="synthetic frame width")
    parser.add_argument("--height", type=int, default=480, help="synthetic frame height")
    parser.add_argument("--input-size", type=int, default=640, help="square model input size")
    parser.add_argument(
        "--synthetic",
        choices=("zeros", "random", "gradient"),
        default="random",
        help="synthetic input pattern",
    )
    parser.add_argument("--cuda", action="store_true", help="use ONNX Runtime CUDA provider when available")
    args = parser.parse_args()
    if args.runs <= 0:
        parser.error("--runs must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    return args


if __name__ == "__main__":
    raise SystemExit(run_benchmark(parse_args()))
