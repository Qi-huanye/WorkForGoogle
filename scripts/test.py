import numpy as np
import onnxruntime as ort
import cv2   # 仅用于读取图片，如果你不需要实际图片可以跳过

# 1. 加载 ONNX 模型
model_path = "../model/runs_0.7k/detect/train_0.7k/weights/best.onnx"
sess = ort.InferenceSession(model_path)

# 2. 查看模型输入输出信息
print("=== 模型输入 ===")
for inp in sess.get_inputs():
    print(f"名称: {inp.name}, 形状: {inp.shape}, 类型: {inp.type}")

print("\n=== 模型输出 ===")
for out in sess.get_outputs():
    print(f"名称: {out.name}, 形状: {out.shape}, 类型: {out.type}")

# 3. 构造输入数据
# 假设模型输入形状为 [1, 3, 640, 640]，数据类型为 float32
input_name = sess.get_inputs()[0].name
input_shape = sess.get_inputs()[0].shape
# 如果形状中含有 -1（动态维度），需要指定具体值
batch_size = 1
channels = 3
height = 640
width = 640
if input_shape[0] == -1:
    batch_size = 1
if input_shape[2] != -1:
    height = input_shape[2]
if input_shape[3] != -1:
    width = input_shape[3]

# 生成随机输入（符合模型预期）
random_input = np.random.randn(batch_size, channels, height, width).astype(np.float32)

# 如果你有实际图片，可以按以下方式预处理（示例）
# img = cv2.imread("test.jpg")
# img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
# img = cv2.resize(img, (width, height))
# img = img.astype(np.float32) / 255.0
# img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
# img = np.expand_dims(img, axis=0)   # 增加 batch 维度

# 4. 运行推理
outputs = sess.run(None, {input_name: random_input})

# 5. 查看输出形状
print("\n=== 推理结果 ===")
for idx, out in enumerate(outputs):
    print(f"输出 {idx} 形状: {out.shape}")

# 如果输出是多维，可以尝试打印前几个值
if len(outputs) == 1:
    out = outputs[0]
    print(f"输出数值范围: [{out.min()}, {out.max()}]")
    print("前10个值:", out.flatten()[:10])