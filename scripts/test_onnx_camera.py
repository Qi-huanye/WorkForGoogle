#!/usr/bin/env python3
"""
测试ONNX模型的简单摄像头程序 (适配 YOLO 标准输出)
"""

import cv2
import onnxruntime as rt
import numpy as np
import os

MODEL_PATH = "best.onnx"
CONFIDENCE_THRESHOLD = 0.5
CAMERA_INDEX = 2

def load_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    sess_options = rt.SessionOptions()
    sess_options.intra_op_num_threads = 4
    sess_options.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
    return rt.InferenceSession(model_path, sess_options)

def preprocess_image(image, target_size=640):
    """Letterbox 缩放（保持宽高比）- 与 Ultralytics YOLO 一致"""
    h, w = image.shape[:2]

    # 计算缩放因子（保持宽高比）
    scale = min(target_size / w, target_size / h)
    new_w, new_h = int(w * scale), int(h * scale)

    # 缩放图像
    resized = cv2.resize(image, (new_w, new_h))

    # 创建 letterbox（黑色填充）
    canvas = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized

    # 颜色空间转换和归一化
    canvas = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    normalized = canvas.astype(np.float32) / 255.0
    input_data = np.transpose(normalized, (2, 0, 1))[np.newaxis, :]

    # 返回模型输入、原始尺寸、缩放因子和偏移量（用于后处理）
    return input_data.astype(np.float32), (h, w), scale, (x_offset, y_offset)

def nms(detections, iou_threshold=0.45):
    """
    非极大值抑制：过滤掉重叠过多的框

    Args:
        detections: 检测框列表
        iou_threshold: IoU 阈值（超过此值的框被认为是重叠的）

    Returns:
        过滤后的检测框列表
    """
    if not detections:
        return detections

    # 按置信度降序排序
    detections = sorted(detections, key=lambda x: x['confidence'], reverse=True)

    keep = []
    while len(detections) > 0:
        # 保留置信度最高的框
        best = detections.pop(0)
        keep.append(best)

        # 计算 best 与其他框的 IoU，移除重叠过多的
        remaining = []
        for det in detections:
            # 计算 IoU
            x1_inter = max(best['x_min'], det['x_min'])
            y1_inter = max(best['y_min'], det['y_min'])
            x2_inter = min(best['x_max'], det['x_max'])
            y2_inter = min(best['y_max'], det['y_max'])

            if x2_inter > x1_inter and y2_inter > y1_inter:
                inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
            else:
                inter_area = 0

            best_area = (best['x_max'] - best['x_min']) * (best['y_max'] - best['y_min'])
            det_area = (det['x_max'] - det['x_min']) * (det['y_max'] - det['y_min'])
            union_area = best_area + det_area - inter_area

            iou = inter_area / union_area if union_area > 0 else 0

            # 保留 IoU 较小的框（不重叠）
            if iou < iou_threshold:
                remaining.append(det)

        detections = remaining

    return keep


def postprocess_detections(output, original_size, scale, offsets, conf_threshold=0.5):
    """
    后处理：YOLO 原始输出格式 [1, 5, 8400] -> [batch, channels, num_predictions]
    其中 channels = [x, y, w, h, conf] (不包括类别信息，单类模型)

    Args:
        output: 模型输出，形状 [1, 5, 8400]
        original_size: (h, w) 原始摄像头分辨率
        scale: letterbox 缩放因子
        offsets: (x_offset, y_offset) letterbox 偏移量
        conf_threshold: 置信度阈值
    """
    detections = []
    h, w = original_size
    x_offset, y_offset = offsets

    # 处理 batch 维度
    if len(output.shape) == 3:
        output = output[0]  # 取第一个 batch

    # output 现在的形状应该是 [5, 8400]
    # 5 个通道: [x_center, y_center, width, height, confidence]
    # 8400 个预测点

    if output.shape[0] != 5:
        print(f"警告：输出通道数 {output.shape[0]} 不是 5")
        return detections

    x_centers = output[0]  # [8400]
    y_centers = output[1]  # [8400]
    widths = output[2]     # [8400]
    heights = output[3]    # [8400]
    confidences = output[4]  # [8400]

    # 遍历所有预测
    for i in range(len(confidences)):
        confidence = confidences[i]

        if confidence < conf_threshold:
            continue

        # YOLO 输出坐标相对于 640x640 的 letterbox 图像（中心+宽高格式）
        x_center = x_centers[i]
        y_center = y_centers[i]
        bbox_w = widths[i]
        bbox_h = heights[i]

        # ============ 坐标映射 ============
        # 步骤1：移除 letterbox 偏移
        x_center_no_pad = (x_center - x_offset) / scale
        y_center_no_pad = (y_center - y_offset) / scale
        bbox_w_orig = bbox_w / scale
        bbox_h_orig = bbox_h / scale

        # 步骤2：转换为 xyxy 格式
        x1 = x_center_no_pad - bbox_w_orig / 2
        y1 = y_center_no_pad - bbox_h_orig / 2
        x2 = x_center_no_pad + bbox_w_orig / 2
        y2 = y_center_no_pad + bbox_h_orig / 2

        # 步骤3：边界限制
        x_min = max(0, int(x1))
        y_min = max(0, int(y1))
        x_max = min(w, int(x2))
        y_max = min(h, int(y2))

        # 过滤掉无效的边界框
        if x_max <= x_min or y_max <= y_min:
            continue

        detections.append({
            'x_min': x_min, 'y_min': y_min,
            'x_max': x_max, 'y_max': y_max,
            'confidence': float(confidence),
            'class_id': 0  # 单类模型，默认为 0
        })

    # 应用 NMS 过滤重叠的框
    detections = nms(detections, iou_threshold=0.45)

    return detections

def draw_detections(image, detections):
    result = image.copy()
    for det in detections:
        x_min, y_min, x_max, y_max = det['x_min'], det['y_min'], det['x_max'], det['y_max']
        conf = det['confidence']
        cv2.rectangle(result, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        label = f"{conf:.2f}"
        cv2.putText(result, label, (x_min, max(0, y_min-5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
    return result

def main():
    print("="*60)
    print("ONNX YOLO 模型摄像头测试程序 (带画框)")
    print("="*60)

    print(f"[1] 加载模型: {MODEL_PATH}")
    try:
        session = load_model(MODEL_PATH)
        print("✓ 模型加载成功")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return

    input_name = session.get_inputs()[0].name
    input_shape = session.get_inputs()[0].shape
    print(f"  输入: {input_name} {input_shape}")

    output_name = session.get_outputs()[0].name
    output_shape = session.get_outputs()[0].shape
    print(f"  输出: {output_name} {output_shape}")

    print(f"\n[2] 打开摄像头 (索引: {CAMERA_INDEX})")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("✗ 无法打开摄像头")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    print("✓ 摄像头已打开")

    print(f"\n[3] 开始推理 (置信度阈值: {CONFIDENCE_THRESHOLD})")
    print("按 'q' 退出\n")

    frame_count = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

            input_data, original_size, scale, offsets = preprocess_image(frame)
            outputs = session.run(None, {input_name: input_data})
            detections = postprocess_detections(outputs[0], original_size, scale, offsets, CONFIDENCE_THRESHOLD)
            result_frame = draw_detections(frame, detections)

            info = f"Frame: {frame_count} | Detections: {len(detections)}"
            cv2.putText(result_frame, info, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.imshow("ONNX YOLO Detection", result_frame)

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