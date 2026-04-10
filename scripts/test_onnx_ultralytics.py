#!/usr/bin/env python3
"""
用 Ultralytics 官方方式测试 ONNX 模型，作为参考
"""

from ultralytics import YOLO
import cv2

MODEL_PATH = "best.onnx"
CONFIDENCE_THRESHOLD = 0.5
CAMERA_INDEX = 2

print("="*60)
print("使用 Ultralytics 官方方式测试 ONNX 模型")
print("="*60)

# Ultralytics 支持直接加载 ONNX 模型
model = YOLO(MODEL_PATH)
print(f"✓ 模型已加载")

print(f"\n[打开摄像头]")
cap = cv2.VideoCapture(CAMERA_INDEX)
if not cap.isOpened():
    print("✗ 无法打开摄像头")
    exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
print("✓ 摄像头已打开")

print(f"\n[开始推理] (按 'q' 退出)\n")

frame_count = 0
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # 用 Ultralytics 推理
        results = model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
        result_frame = results[0].plot()

        detections = len(results[0].boxes) if results[0].boxes is not None else 0
        info_text = f"Frame: {frame_count} | Detections: {detections}"
        cv2.putText(result_frame, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Ultralytics ONNX Detection", result_frame)

        if frame_count % 30 == 0:
            print(f"Frame {frame_count}: {detections} detections")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\n中断")
finally:
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n共处理 {frame_count} 帧")
