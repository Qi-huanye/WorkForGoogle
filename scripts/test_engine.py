#!/usr/bin/env python3
"""
TensorRT 引擎摄像头测试程序（兼容 TensorRT 10.x）
修复了数组广播错误
"""

import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit
import os

# ============ 配置 ============
ENGINE_PATH = "best_fp16.engine"
CONFIDENCE_THRESHOLD = 0.4
IOU_THRESHOLD = 0.45
CAMERA_INDEX = 2
INPUT_SIZE = 640


class TensorRTInference:
    def __init__(self, engine_path):
        self.engine_path = engine_path
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self._load_engine()
        self.context = self.engine.create_execution_context()
        self._get_bindings_info()
        self._allocate_buffers()

    def _load_engine(self):
        if not os.path.exists(self.engine_path):
            raise FileNotFoundError(f"Engine file not found: {self.engine_path}")
        with open(self.engine_path, "rb") as f:
            engine_data = f.read()
        engine = self.runtime.deserialize_cuda_engine(engine_data)
        if engine is None:
            raise RuntimeError("Failed to deserialize TensorRT engine")
        print("✓ TensorRT 引擎加载成功")
        return engine

    def _get_bindings_info(self):
        self.num_io = self.engine.num_io_tensors
        self.input_names = []
        self.output_names = []
        self.input_shapes = []
        self.output_shapes = []

        for i in range(self.num_io):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            shape = self.engine.get_tensor_shape(name)
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
                self.input_shapes.append(shape)
            else:
                self.output_names.append(name)
                self.output_shapes.append(shape)

        self.input_name = self.input_names[0]
        self.output_name = self.output_names[0]
        self.input_shape = self.input_shapes[0]
        self.output_shape = self.output_shapes[0]
        print(f"  输入: {self.input_name} {self.input_shape}")
        print(f"  输出: {self.output_name} {self.output_shape}")

    def _allocate_buffers(self):
        self.input_volume = trt.volume(self.input_shape)
        self.h_input = np.zeros(self.input_volume, dtype=np.float32)
        self.d_input = cuda.mem_alloc(self.h_input.nbytes)

        self.output_volume = trt.volume(self.output_shape)
        self.h_output = np.zeros(self.output_volume, dtype=np.float32)
        self.d_output = cuda.mem_alloc(self.h_output.nbytes)

        self.stream = cuda.Stream()

    def infer(self, input_tensor):
        # input_tensor 形状应为 (1,3,640,640)
        np.copyto(self.h_input, input_tensor.ravel())
        cuda.memcpy_htod_async(self.d_input, self.h_input, self.stream)

        self.context.set_tensor_address(self.input_name, int(self.d_input))
        self.context.set_tensor_address(self.output_name, int(self.d_output))
        self.context.execute_async_v3(self.stream.handle)

        cuda.memcpy_dtoh_async(self.h_output, self.d_output, self.stream)
        self.stream.synchronize()

        return self.h_output.reshape(self.output_shape)


def preprocess_image(image, target_size=640):
    h, w = image.shape[:2]
    scale = min(target_size / w, target_size / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(image, (new_w, new_h))
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    normalized = canvas.astype(np.float32) / 255.0
    input_tensor = np.transpose(normalized, (2, 0, 1))[np.newaxis, :]
    return input_tensor.astype(np.float32), (h, w), scale, (x_offset, y_offset)


def nms(detections, iou_threshold=0.45):
    if not detections:
        return detections
    detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)
    keep = []
    while detections:
        best = detections.pop(0)
        keep.append(best)
        remaining = []
        for det in detections:
            x1_i = max(best['x_min'], det['x_min'])
            y1_i = max(best['y_min'], det['y_min'])
            x2_i = min(best['x_max'], det['x_max'])
            y2_i = min(best['y_max'], det['y_max'])
            if x2_i > x1_i and y2_i > y1_i:
                inter = (x2_i - x1_i) * (y2_i - y1_i)
            else:
                inter = 0
            area_best = (best['x_max'] - best['x_min']) * (best['y_max'] - best['y_min'])
            area_det = (det['x_max'] - det['x_min']) * (det['y_max'] - det['y_min'])
            union = area_best + area_det - inter
            iou = inter / union if union > 0 else 0
            if iou < iou_threshold:
                remaining.append(det)
        detections = remaining
    return keep


def postprocess_detections(output, original_size, scale, offsets,
                           conf_threshold=0.5, iou_threshold=0.45):
    detections = []
    h, w = original_size
    x_offset, y_offset = offsets

    if len(output.shape) == 3:
        output = output[0]  # (C, N)

    if output.shape[0] == 5:
        # 单类格式: [x, y, w, h, conf]
        xc = output[0]
        yc = output[1]
        bw = output[2]
        bh = output[3]
        conf = output[4]
        for i in range(len(conf)):
            if conf[i] < conf_threshold:
                continue
            xc_orig = (xc[i] - x_offset) / scale
            yc_orig = (yc[i] - y_offset) / scale
            bw_orig = bw[i] / scale
            bh_orig = bh[i] / scale
            x1 = xc_orig - bw_orig/2
            y1 = yc_orig - bh_orig/2
            x2 = xc_orig + bw_orig/2
            y2 = yc_orig + bh_orig/2
            x_min = max(0, int(x1))
            y_min = max(0, int(y1))
            x_max = min(w, int(x2))
            y_max = min(h, int(y2))
            if x_max > x_min and y_max > y_min:
                detections.append({
                    'x_min': x_min, 'y_min': y_min,
                    'x_max': x_max, 'y_max': y_max,
                    'confidence': float(conf[i]),
                    'class_id': 0
                })
    elif output.shape[0] == 84:
        predictions = output.T
        boxes = predictions[:, :4]
        scores = predictions[:, 4:]
        max_scores = np.max(scores, axis=1)
        class_ids = np.argmax(scores, axis=1)
        mask = max_scores >= conf_threshold
        boxes = boxes[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]
        for i in range(len(boxes)):
            xc, yc, bw, bh = boxes[i]
            conf = max_scores[i]
            cls_id = class_ids[i]
            xc_orig = (xc - x_offset) / scale
            yc_orig = (yc - y_offset) / scale
            bw_orig = bw / scale
            bh_orig = bh / scale
            x1 = xc_orig - bw_orig/2
            y1 = yc_orig - bh_orig/2
            x2 = xc_orig + bw_orig/2
            y2 = yc_orig + bh_orig/2
            x_min = max(0, int(x1))
            y_min = max(0, int(y1))
            x_max = min(w, int(x2))
            y_max = min(h, int(y2))
            if x_max > x_min and y_max > y_min:
                detections.append({
                    'x_min': x_min, 'y_min': y_min,
                    'x_max': x_max, 'y_max': y_max,
                    'confidence': float(conf),
                    'class_id': int(cls_id)
                })
    else:
        print(f"警告：未知输出通道数 {output.shape[0]}，跳过")
        return []

    detections = nms(detections, iou_threshold)
    return detections


def draw_detections(image, detections):
    result = image.copy()
    for det in detections:
        x1, y1, x2, y2 = det['x_min'], det['y_min'], det['x_max'], det['y_max']
        conf = det['confidence']
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{conf:.2f}"
        cv2.putText(result, label, (x1, max(0, y1-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
    return result


def main():
    print("=" * 60)
    print("TensorRT 引擎摄像头测试程序")
    print("=" * 60)

    print(f"[1] 加载引擎: {ENGINE_PATH}")
    try:
        trt_infer = TensorRTInference(ENGINE_PATH)
    except Exception as e:
        print(f"✗ 引擎加载失败: {e}")
        return

    print(f"\n[2] 打开摄像头 (索引: {CAMERA_INDEX})")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("✗ 无法打开摄像头")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("✓ 摄像头已打开")

    print(f"\n[3] 开始推理 (置信度阈值: {CONFIDENCE_THRESHOLD}, IoU: {IOU_THRESHOLD})")
    print("按 'q' 退出\n")

    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

            input_tensor, orig_size, scale, offsets = preprocess_image(frame, INPUT_SIZE)
            output = trt_infer.infer(input_tensor)
            detections = postprocess_detections(output, orig_size, scale, offsets,
                                                CONFIDENCE_THRESHOLD, IOU_THRESHOLD)
            result_frame = draw_detections(frame, detections)

            info = f"Frame: {frame_count} | Detections: {len(detections)}"
            cv2.putText(result_frame, info, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.imshow("TensorRT YOLO Detection", result_frame)

            if frame_count % 30 == 0:
                print(f"Frame {frame_count}: {len(detections)} detections")

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    except KeyboardInterrupt:
        print("\n中断")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"\n共处理 {frame_count} 帧")
        print("程序结束")


if __name__ == "__main__":
    main()