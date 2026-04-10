from ultralytics import YOLO

model = YOLO("yolo26n.pt")

# 开始训练模型
results = model.train(
    data="/home/wanan/Code/code/WorkForGoogle/dataset/sea_cucumber_yolo_dataset/sea_cucumber_dataset.yaml",  # 数据集配置文件路径
    epochs=500,                   # 训练轮数
    imgsz=640,                    # 输入图片尺寸
    batch=0.70,                     # 批次大小
    device=0,                     # 使用哪个GPU，如果只有CPU则设为 'cpu'
    name="train_0.7k",         # 本次训练的文件夹名称
    patience = 50,
    exist_ok=True,                 # 如果文件夹已存在，是否覆盖
    cache = True,                    # 是否将数据集缓存到内存中以加速训练
)