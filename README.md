# 海参检测系统

## 必要说明
    YOLO模型：best_fp16.engine(以yolo11n.pt作为预训练模型)
    相机：RealSense RGB-D相机(640×480@30fps)
    参数调整：config/default.yaml
    输出格式：位置（x,y,z）
            四元数（w,x,y,z）
    部分版本：TensorRT 10.16.0.72
            CUDA 13.2

## 系统架构

```
RealSense 摄像头 (RGB-D)
    ↓
Frame（帧管理）
    ↓
SeaCucumberDetector（集成控制器）
    ├── TensorRT推理 (YOLO11 2D检测)
    ├── 点云处理（离群点去除）
    └── PoseEstimator（6D位姿→四元数）
    ↓
CucumberDetectionResult（位置+四元数+置信度）
    ↓
机械臂控制系统（QT上位机）
```

## 文件结构

```
WorkForGoogle/
├── include/sea_cucumber_detect/
│   ├── sea_cucumber.h          # 集成检测器（核心类）
│   ├── frame.h                 # 帧管理（RGB-D图像+点云）
│   ├── camera.h                # 相机模型（内外参+坐标变换）
│   ├── detector.h              # TensorRT推理引擎
│   ├── pose_estimator.h        # 位姿估计（PCA主轴）
│   ├── pointcloud.h            # 点云处理（离群点去除）
│   └── type.h                  # 数据结构定义
│
├── src/
│   ├── sea_cucumber.cpp        # 检测器实现
│   ├── frame.cpp               # 帧处理实现
│   ├── camera.cpp              # 相机实现
│   ├── detector.cpp            # TensorRT实现
│   ├── pose_estimator.cpp      # 位姿估计实现
│   └── pointcloud.cpp          # 点云处理实现
│
├── app/
│   └── sea_cucumber_main.cpp   # 主程序（主要应用）
│
└── model/
    └── best_fp16.engine        # TensorRT 引擎
```

## 编译步骤

### 1. 安装依赖

```bash
# Ubuntu 20.04/22.04
sudo apt-get install -y \
    libopencv-dev \
    librealsense2-dev \
    libeigen3-dev \
    libgoogle-glog-dev

# CUDA 工具包（已假设已安装）
# TensorRT 10.x（已假设已安装在 /usr/local/TensorRT-10.16.0.72）
```

### 2. 创建并进入构建目录

```bash
cd /data/code/WorkForGoogle
mkdir -p build
cd build
```

### 3. 运行 CMake

```bash
cmake ..
```

### 4. 编译

```bash
make -j$(nproc)
```

编译完成后，可执行文件位置：
- 海参检测主程序：`build/sea_cucumber_main`

## 使用方法

### 启动海参检测系统

```bash
cd /data/code/WorkForGoogle/build
./sea_cucumber_main
```

### 程序输出

1. **控制台输出**（日志）：
   - 设备初始化状态
   - 相机内参信息
   - 每帧处理时间和FPS
   - 检测结果（位置、四元数、置信度）

2. **可视化窗口**：
   - RGB Stream：彩色图 + 检测结果
   - Depth Stream：深度图（灰度显示）

3. **按键控制**：
   - ESC：退出程序

### 程序退出

按 **ESC** 键，程序会：
1. 停止摄像头数据流
2. 关闭所有显示窗口
3. 输出性能统计（总帧数、平均FPS、平均检测数）
4. 正常结束

## 关键类使用说明

### SeaCucumberDetector（主控制器）

```cpp
// 初始化
SeaCucumberDetector detector;
detector.initialize("./model/best_fp16.engine", camera);

// 配置参数
detector.setDetectionParams(0.5f, 0.45f);      // YOLO置信度、IoU阈值
detector.setPointCloudParams(0.05f, 10);       // 点云去噪参数
detector.setDepthRange(0.1f, 10.0f);           // 深度范围
detector.setVerbose(true);                      // 详细日志

// 处理单帧
CucumberDetectionResult result = detector.processFrame(rgb_image, depth_image);

// 获取所有检测
std::vector<CucumberDetectionResult> results = detector.processFrameMultiple(rgb_image, depth_image);

// 获取统计信息
std::string stats = detector.getStatistics();
```

### CucumberDetectionResult（检测结果）

```cpp
struct CucumberDetectionResult {
    bool valid;                          // 是否检测到海参
    Vec3 position;                       // 位置 (x, y, z) 单位：米
    Eigen::Quaternionf quaternion;       // 四元数 (w, x, y, z)
    float confidence;                    // 置信度 [0, 1]
    uint64_t timestamp_us;               // 时间戳（微秒）
};
```

### Camera（相机模型）

```cpp
// 从 RealSense 创建（在主程序中已完成）
Camera camera = create_camera_from_realsense(profile);

// 设置深度范围
camera.setDepthRange(0.1f, 10.0f);

// 检查是否标定
if (!camera.isCalibrated()) {
    throw std::runtime_error("Camera not calibrated");
}
```

## 数据流说明

### 单帧处理流程

```
输入：RGB图像(CV_8UC3) + 深度图(CV_16UC1)
         ↓
    Frame对象（计算点云）
         ↓
    YOLO11检测（TensorRT推理）
         ↓
    对每个检测框：
    ├── 提取点云（ROI内的像素）
    ├── 去除离群点（半径法）
    ├── 计算重心（位置）
    ├── 计算PCA主轴（朝向）
    └── 转换为四元数
         ↓
    选择置信度最高的结果
         ↓
输出：CucumberDetectionResult（位置+四元数+置信度）
```





**最后更新**: 2026-04-10
**版本**: 1.0.0