# GPU Migration Notes

This project currently has two runtime layers:

1. Camera-free 2D detection with ONNX Runtime.
2. Full C++ RGB-D pose estimation with TensorRT, RealSense/ZED, and CUDA.

Use the ONNX path as the portability baseline before debugging camera SDKs or TensorRT.

## Conda Environment

The local environment prepared for camera-free validation is:

```bash
conda activate /home/qihuanye/envs/workforgoogle-py310
python -m pip install -r requirements-onnx.txt
```

The environment is Python 3.10 because the original active Python 3.14 environment is not a good target for OpenCV, ONNX Runtime, PyTorch, and TensorRT bindings.

## Camera-Free ONNX Baseline

Run detection on a single image:

```bash
python scripts/detect_image_onnx.py \
  --image path/to/image.jpg \
  --model model/best.onnx \
  --out outputs/detect_onnx.jpg
```

The script uses the same 640x640 letterbox logic and `[1, 5, 8400]` output layout as the C++ TensorRT path. It prints the active ONNX Runtime providers, detection count, confidence, and box coordinates.

If ONNX Runtime GPU support is installed, request CUDA with:

```bash
python scripts/detect_image_onnx.py \
  --image path/to/image.jpg \
  --model model/best.onnx \
  --out outputs/detect_onnx_cuda.jpg \
  --cuda
```

The script falls back to CPU if `CUDAExecutionProvider` is not available in the active Python environment.

## GPU/TensorRT Target

For the full GPU path, validate these in your normal terminal, not only inside the Codex sandbox:

```bash
nvidia-smi
python -c "import tensorrt as trt; print(trt.__version__)"
python -c "import pycuda.driver as cuda; cuda.init(); print(cuda.Device(0).name())"
```

The existing C++ code expects:

- CUDA runtime headers and libraries.
- TensorRT 10.x headers and `libnvinfer.so`.
- OpenCV.
- Eigen and Sophus.
- glog.
- RealSense SDK or ZED SDK for live camera input.

The current `sea_cucumber_main` executable is not camera-free. Without RealSense or ZED hardware, use the ONNX baseline first or add an RGB-D file replay executable before working on 3D pose estimation.

## Recommended Migration Order

1. Keep `model/best.onnx` as the correctness baseline.
2. Compare ONNX Runtime CPU and CUDA outputs on the same image.
3. Rebuild `model/best_fp16.engine` on the target GPU and TensorRT version.
4. Compare TensorRT output shape and boxes against ONNX on the same image.
5. Add RGB-D file replay for pose estimation before relying on live camera streams.
6. Only then tune C++ real-time performance.

This order keeps GPU, TensorRT, camera SDK, and pose estimation failures separable.
