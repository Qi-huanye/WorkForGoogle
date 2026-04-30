# Camera-Free Baseline

This baseline exists to validate the detector without RealSense, ZED, TensorRT, or live camera input.

It uses:

- `model/best.onnx`
- ONNX Runtime
- OpenCV image loading/writing
- The same 640x640 letterbox preprocessing used by the C++ TensorRT path
- The same `[1, 5, 8400]` single-class output layout used by the current model

## Environment

Use the Python 3.10 conda environment:

```bash
conda activate /home/qihuanye/envs/workforgoogle-py310
python -m pip install -r requirements-onnx.txt
```

## Run One Image

```bash
python scripts/detect_image_onnx.py \
  --image path/to/image.jpg \
  --model model/best.onnx \
  --out outputs/baseline.jpg
```

Useful thresholds:

```bash
python scripts/detect_image_onnx.py \
  --image path/to/image.jpg \
  --conf 0.35 \
  --iou 0.5 \
  --out outputs/baseline_conf035.jpg
```

The script prints:

- ONNX Runtime provider list
- Detection count
- Confidence and bounding box for each detection
- Output image path

## Verify Baseline Logic

```bash
python -B -m unittest discover -s tests -v
```

The tests cover:

- 640x640 letterbox preprocessing
- Coordinate restoration from model space to original image space
- NMS behavior

## Speed Baseline

Run a synthetic-input benchmark when no real image or camera is available:

```bash
python scripts/benchmark_onnx.py \
  --model model/best.onnx \
  --warmup 5 \
  --runs 20 \
  --synthetic random
```

Example CPU result from `/home/qihuanye/envs/workforgoogle-py310`:

```text
providers: ['CPUExecutionProvider']
warmup: 5
runs: 20
preprocess avg: 10.242 ms
inference  avg: 52.724 ms
postprocess avg: 0.097 ms
total      avg: 63.068 ms
fps: 15.86
```

This benchmark is for speed only. It uses synthetic images, so it does not validate detection quality.

## Current Scope

Included:

- Single-image 2D detection
- CPU ONNX Runtime baseline
- Synthetic-input speed benchmark
- Optional `--cuda` provider selection if ONNX Runtime CUDA is installed
- Output image with 2D boxes

Not included yet:

- RealSense or ZED camera input
- Depth image loading
- 3D point cloud generation
- Pose estimation
- TensorRT engine execution
- Performance tuning

Keep this baseline stable before adding GPU or camera-specific changes.
