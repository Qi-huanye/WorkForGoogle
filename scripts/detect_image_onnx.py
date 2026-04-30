#!/usr/bin/env python3
"""Run camera-free sea cucumber detection on one RGB image with ONNX Runtime."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import onnxruntime as ort


@dataclass(frozen=True)
class LetterboxMeta:
    original_width: int
    original_height: int
    input_size: int
    scale: float
    offset_x: int
    offset_y: int


@dataclass(frozen=True)
class Detection:
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    confidence: np.float32
    class_id: int = 0


def preprocess_image(image: np.ndarray, input_size: int = 640) -> tuple[np.ndarray, LetterboxMeta]:
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be a BGR uint8 image with shape HxWx3")

    original_height, original_width = image.shape[:2]
    scale = min(input_size / original_width, input_size / original_height)
    resized_width = int(original_width * scale)
    resized_height = int(original_height * scale)
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    offset_x = (input_size - resized_width) // 2
    offset_y = (input_size - resized_height) // 2
    canvas[offset_y : offset_y + resized_height, offset_x : offset_x + resized_width] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = rgb.astype(np.float32) / 255.0
    tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis, :]

    meta = LetterboxMeta(
        original_width=original_width,
        original_height=original_height,
        input_size=input_size,
        scale=scale,
        offset_x=offset_x,
        offset_y=offset_y,
    )
    return tensor.astype(np.float32), meta


def compute_iou(a: Detection, b: Detection) -> float:
    x1 = max(a.x_min, b.x_min)
    y1 = max(a.y_min, b.y_min)
    x2 = min(a.x_max, b.x_max)
    y2 = min(a.y_max, b.y_max)
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a.x_max - a.x_min) * max(0, a.y_max - a.y_min)
    area_b = max(0, b.x_max - b.x_min) * max(0, b.y_max - b.y_min)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def apply_nms(detections: Iterable[Detection], iou_threshold: float) -> list[Detection]:
    pending = sorted(detections, key=lambda det: float(det.confidence), reverse=True)
    keep: list[Detection] = []
    while pending:
        best = pending.pop(0)
        keep.append(best)
        pending = [det for det in pending if compute_iou(best, det) < iou_threshold]
    return keep


def postprocess_detections(
    output: np.ndarray,
    meta: LetterboxMeta,
    conf_threshold: float = 0.45,
    iou_threshold: float = 0.5,
) -> list[Detection]:
    predictions = output[0] if output.ndim == 3 else output
    if predictions.shape[0] != 5:
        raise ValueError(f"expected output channels=5, got shape {output.shape}")

    detections: list[Detection] = []
    xc, yc, bw, bh, conf = predictions
    for idx in np.where(conf >= conf_threshold)[0]:
        x_center = (xc[idx] - meta.offset_x) / meta.scale
        y_center = (yc[idx] - meta.offset_y) / meta.scale
        width = bw[idx] / meta.scale
        height = bh[idx] / meta.scale

        x_min = max(0, int(x_center - width * 0.5))
        y_min = max(0, int(y_center - height * 0.5))
        x_max = min(meta.original_width, int(x_center + width * 0.5))
        y_max = min(meta.original_height, int(y_center + height * 0.5))

        if x_max > x_min and y_max > y_min:
            detections.append(
                Detection(
                    x_min=x_min,
                    y_min=y_min,
                    x_max=x_max,
                    y_max=y_max,
                    confidence=np.float32(conf[idx]),
                )
            )

    return apply_nms(detections, iou_threshold)


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    result = image.copy()
    for det in detections:
        cv2.rectangle(result, (det.x_min, det.y_min), (det.x_max, det.y_max), (0, 255, 0), 2)
        label = f"{float(det.confidence):.2f}"
        cv2.putText(
            result,
            label,
            (det.x_min, max(0, det.y_min - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
        )
    return result


def choose_providers(use_cuda: bool) -> list[str]:
    available = ort.get_available_providers()
    providers: list[str] = []
    if use_cuda and "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def run_detection(args: argparse.Namespace) -> int:
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"failed to read image: {args.image}")

    providers = choose_providers(args.cuda)
    session = ort.InferenceSession(str(args.model), providers=providers)
    input_name = session.get_inputs()[0].name
    tensor, meta = preprocess_image(image, args.input_size)
    output = session.run(None, {input_name: tensor})[0]
    detections = postprocess_detections(output, meta, args.conf, args.iou)

    rendered = draw_detections(image, detections)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.out), rendered):
        raise RuntimeError(f"failed to write output image: {args.out}")

    print(f"providers: {session.get_providers()}")
    print(f"detections: {len(detections)}")
    for idx, det in enumerate(detections):
        print(
            f"{idx}: conf={float(det.confidence):.3f} "
            f"box=({det.x_min},{det.y_min},{det.x_max},{det.y_max})"
        )
    print(f"output: {args.out}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="input BGR/RGB image path")
    parser.add_argument("--model", type=Path, default=Path("model/best.onnx"), help="ONNX model path")
    parser.add_argument("--out", type=Path, default=Path("outputs/detect_onnx.jpg"), help="output image path")
    parser.add_argument("--input-size", type=int, default=640, help="square model input size")
    parser.add_argument("--conf", type=float, default=0.45, help="confidence threshold")
    parser.add_argument("--iou", type=float, default=0.5, help="NMS IoU threshold")
    parser.add_argument("--cuda", action="store_true", help="use ONNX Runtime CUDA provider when available")
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(run_detection(parse_args()))
