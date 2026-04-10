import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # 自动初始化CUDA
import numpy as np

# 1. 创建TensorRT构建器
TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
EXPLICIT_BATCH = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)

with trt.Builder(TRT_LOGGER) as builder, \
     builder.create_network(EXPLICIT_BATCH) as network, \
     trt.OnnxParser(network, TRT_LOGGER) as parser:

    # 2. 设置构建配置，这里启用FP16加速
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)  # 启用FP16，也可以尝试 INT8
    
    # 3. 读取并解析ONNX模型
    with open("best.onnx", "rb") as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            raise RuntimeError("Failed to parse ONNX model")

    # 4. 构建引擎
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("Failed to build TensorRT engine")

    # 5. 保存引擎到文件
    with open("best_fp16.engine", "wb") as f:
        f.write(engine)