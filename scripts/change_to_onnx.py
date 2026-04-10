from ultralytics import YOLO

model = YOLO("best.pt")

# 推荐的转换参数：无内置NMS，让Python端处理
model.export(
    format="onnx",
    imgsz=640,          # 固定输入尺寸
    batch=1,            # 固定批次大小
    device=0,           # 0=GPU, 用于导出
    dynamic=False,      # 禁用动态尺寸
    simplify=True,      # 简化模型图
    nms=False           # 不内置NMS
)