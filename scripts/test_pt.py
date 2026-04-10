#!/usr/bin/env python3
"""
测试 YOLOv11 PyTorch 模型的摄像头程序
基于 Ultralytics YOLO 库实现，支持 .pt 模型文件
主要演示：
1. 如何加载 YOLOv11 .pt 模型
2. 如何调用摄像头
3. 如何进行推理和绘制结果
"""

import cv2
from ultralytics import YOLO
import os

# ============ 配置 ============
MODEL_PATH = "best.pt"          # 请替换为实际路径
CONFIDENCE_THRESHOLD = 0.5         # 置信度阈值
CAMERA_INDEX = 2                   # 0为默认摄像头，可改为其他索引
DEVICE = "cuda"                     # 可选 "cpu" 或 "cuda"（需要GPU支持）


def load_model(model_path, device="cpu"):
    """加载 YOLOv11 PyTorch 模型"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    # 加载模型（Ultralytics 会自动处理网络结构）
    model = YOLO(model_path)
    # 将模型移动到指定设备
    model.to(device)
    print(f"✓ 模型已加载到设备: {device}")
    return model


def main():
    """主函数：加载模型，读取摄像头，进行推理"""

    print("=" * 60)
    print("YOLOv11 PyTorch 模型摄像头测试程序")
    print("=" * 60)

    # 加载模型
    print(f"[1] 加载模型: {MODEL_PATH}")
    try:
        model = load_model(MODEL_PATH, DEVICE)
        print("✓ 模型加载成功")
        # 打印模型信息（可选）
        print(f"  模型类别数: {model.model.model[-1].nc if hasattr(model.model, 'model') else '未知'}")
    except Exception as e:
        print(f"✗ 模型加载失败: {e}")
        return

    # 打开摄像头
    print(f"\n[2] 打开摄像头 (索引: {CAMERA_INDEX})")
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"✗ 无法打开摄像头")
        return

    # 设置摄像头参数（可选）
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    print("✓ 摄像头已打开")

    print(f"\n[3] 开始推理循环 (置信度阈值: {CONFIDENCE_THRESHOLD})")
    print("按 'q' 退出程序\n")

    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("无法读取帧")
                break

            frame_count += 1

            # 推理（Ultralytics 自动处理预处理和后处理）
            results = model(frame, conf=CONFIDENCE_THRESHOLD, device=DEVICE, verbose=False)

            # 绘制结果（直接在原图上绘制，返回绘制后的图像）
            # results[0].plot() 返回 BGR 格式的图像，可直接显示
            result_frame = results[0].plot()

            # 显示统计信息
            detections = len(results[0].boxes) if results[0].boxes is not None else 0
            info_text = f"Frame: {frame_count} | Detections: {detections}"
            cv2.putText(result_frame, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            # 显示图像
            cv2.imshow("YOLOv11 PyTorch Model Test", result_frame)

            # 定期打印信息
            if frame_count % 30 == 0:
                print(f"Frame {frame_count}: {detections} detections")

            # 按 'q' 退出
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    except KeyboardInterrupt:
        print("\n程序被中断")

    finally:
        # 清理资源
        print("\n[4] 清理资源")
        cap.release()
        cv2.destroyAllWindows()
        print(f"✓ 共处理了 {frame_count} 帧")
        print("程序结束")


if __name__ == "__main__":
    main()