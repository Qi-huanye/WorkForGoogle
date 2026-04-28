#include "sea_cucumber_detect/sea_cucumber.h"
#include "sea_cucumber_detect/config.h"
#include <chrono>

namespace sea_cucumber_detect {

// ============ 构造函数 ============

SeaCucumberDetector::SeaCucumberDetector()
    : pose_estimator_(0.05f, 10, 0.3f, 10.0f) {}

SeaCucumberDetector::SeaCucumberDetector(const std::string& engine_path,
                                         const Camera& camera)
    : camera_(camera), pose_estimator_(0.05f, 10, 0.3f, 10.0f) {
    initialize(engine_path, camera);
}

// ============ 初始化 ============

bool SeaCucumberDetector::initialize(const std::string& engine_path,
                                     const Camera& camera) {
    try {
        LOG(INFO) << "Initializing SeaCucumberDetector...";

        // 初始化相机
        camera_ = camera;
        if (!camera_.isCalibrated()) {
            LOG(WARNING) << "Camera is not properly calibrated";
        }

        // 初始化 TensorRT 引擎
        detector_ = std::make_unique<TensorRTInference>(engine_path);
        LOG(INFO) << "TensorRT engine loaded successfully";

        // 初始化位姿估计器
        pose_estimator_.setOutlierParams(0.05f, 10);
        pose_estimator_.setDepthFilterRange(0.3f, 10.0f);

        // 从配置文件读取位姿估计参数（带默认值）
        try {
            size_t min_points = static_cast<size_t>(Config::Get<int>("MIN_POINTS_FOR_POSE_ESTIMATION"));
            float voxel_size = static_cast<float>(Config::Get<double>("voxel_size"));
            pose_estimator_.setMinPointsForPoseEstimation(min_points);
            pose_estimator_.setVoxelSize(voxel_size);
            LOG(INFO) << "Pose estimator configured: min_points=" << min_points
                      << ", voxel_size=" << voxel_size;
        } catch (const std::exception& e) {
            LOG(WARNING) << "Failed to load pose estimator parameters from config: " << e.what()
                        << ". Using defaults.";
        }

        initialized_ = true;
        LOG(INFO) << "SeaCucumberDetector initialized successfully";
        return true;

    } catch (const std::exception& e) {
        LOG(ERROR) << "Failed to initialize: " << e.what();
        initialized_ = false;
        return false;
    }
}

// ============ 检测和处理 ============

CucumberDetectionResult SeaCucumberDetector::processFrame(
    const cv::Mat& rgb_image,
    const cv::Mat& depth_image,
    uint64_t timestamp_us) {

    if (!initialized_) {
        LOG(ERROR) << "Detector not initialized";
        return CucumberDetectionResult{};
    }

    auto start_time = std::chrono::high_resolution_clock::now();

    // 1. 创建 Frame 对象
    static unsigned long frame_id = 0;
    auto frame = Frame::CreateFrame(frame_id++, timestamp_us, rgb_image, depth_image, camera_, true);
    last_frame_ = *frame;

    // 2. 运行 YOLO 检测
    last_detections_ = detectYOLO(*frame);

    if (last_detections_.empty()) {
        return CucumberDetectionResult{};
    }

    // 3. 估计所有检测框的 3D 位姿
    last_poses_ = estimatePoses(*frame, last_detections_);

    // 4. 选择置信度最高的海参
    CucumberDetectionResult best_result;
    float max_confidence = -1.0f;

    for (size_t i = 0; i < last_detections_.size() && i < last_poses_.size(); ++i) {
        float conf = last_detections_[i].confidence;
        if (conf > max_confidence) {
            max_confidence = conf;
            best_result = convertResult(last_detections_[i], last_poses_[i], timestamp_us);
        }
    }

    // 5. 计时
    auto end_time = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    total_frames_++;
    total_detections_ += last_detections_.size();
    total_time_ms_ += elapsed_ms;
    return best_result;
}

CucumberDetectionResult SeaCucumberDetector::processFrame(
    const cv::Mat& rgb_image,
    const cv::Mat& depth_image,
    const rs2::depth_frame& depth_frame,
    uint64_t timestamp_us) {

    if (!initialized_) {
        LOG(ERROR) << "Detector not initialized";
        return CucumberDetectionResult{};
    }

    auto start_time = std::chrono::high_resolution_clock::now();

    static unsigned long frame_id = 0;
    auto frame = Frame::CreateFrame(frame_id++, timestamp_us, rgb_image, depth_image,
                                    depth_frame, camera_, true);
    last_frame_ = *frame;

    // 2. 运行 YOLO 检测
    last_detections_ = detectYOLO(*frame);

    if (last_detections_.empty()) {
        return CucumberDetectionResult{};
    }

    // 3. 估计所有检测框的 3D 位姿
    last_poses_ = estimatePoses(*frame, last_detections_);

    // 4. 选择置信度最高的海参
    CucumberDetectionResult best_result;
    float max_confidence = -1.0f;

    for (size_t i = 0; i < last_detections_.size() && i < last_poses_.size(); ++i) {
        float conf = last_detections_[i].confidence;
        if (conf > max_confidence) {
            max_confidence = conf;
            best_result = convertResult(last_detections_[i], last_poses_[i], timestamp_us);
        }
    }

    // 5. 计时
    auto end_time = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    total_frames_++;
    total_detections_ += last_detections_.size();
    total_time_ms_ += elapsed_ms;
    return best_result;
}

CucumberDetectionResult SeaCucumberDetector::processFrame(
    const cv::Mat& rgb_image,
    const cv::Mat& depth_image,
    const sl::Mat& zed_xyz,
    uint64_t timestamp_us) {

    if (!initialized_) { 
        LOG(ERROR) << "Detector not initialized";
        return CucumberDetectionResult{}; }

    auto start_time = std::chrono::high_resolution_clock::now();

    static unsigned long frame_id = 0;
    auto frame = Frame::CreateFrame(frame_id++, timestamp_us, rgb_image, depth_image,
                                    zed_xyz, camera_, true);
    last_frame_ = *frame;

    last_detections_ = detectYOLO(*frame);
    if (last_detections_.empty()) return CucumberDetectionResult{};

    last_poses_ = estimatePoses(*frame, last_detections_);
    // 4. 选择置信度最高的海参
    CucumberDetectionResult best_result;
    float max_confidence = -1.0f;

    for (size_t i = 0; i < last_detections_.size() && i < last_poses_.size(); ++i) {
        float conf = last_detections_[i].confidence;
        if (conf > max_confidence) {
            max_confidence = conf;
            best_result = convertResult(last_detections_[i], last_poses_[i], timestamp_us);
        }
    }

    // 5. 计时
    auto end_time = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();

    total_frames_++;
    total_detections_ += last_detections_.size();
    total_time_ms_ += elapsed_ms;
    return best_result;
}

// ============ 内部处理 ============

std::vector<Detection> SeaCucumberDetector::detectYOLO(const Frame& frame) {
    if (!detector_) {
        LOG(ERROR) << "Detector not initialized";
        return {};
    }

    // 预处理图像
    float scale = 0.0f;
    cv::Point offset;
    auto input_data = TensorRTInference::preprocessImage(frame.rgb_img_, 640, scale, offset);

    // 运行推理
    auto output_data = detector_->infer(input_data.data());

    // 后处理
    auto detections = TensorRTInference::postprocessDetections(
        output_data.data(),
        detector_->getOutputDims(),
        cv::Size(frame.rgb_img_.cols, frame.rgb_img_.rows),
        scale, offset,
        confidence_threshold_,
        iou_threshold_);

    return detections;
}

std::vector<BoundingBox3D> SeaCucumberDetector::estimatePoses(
    const Frame& frame,
    const std::vector<Detection>& detections) {

    std::vector<BoundingBox3D> poses;
    poses.reserve(detections.size());

    for (const auto& detection : detections) {
        auto pose = pose_estimator_.estimatePoseFromDetection(frame, detection, camera_);
        poses.push_back(pose);
    }

    return poses;
}

Eigen::Quaterniond SeaCucumberDetector::so3ToQuaternion(const SO3& rotation) {
    // 将 SO3 旋转矩阵转换为四元数
    // 使用 Eigen 的内置转换
    Eigen::Quaterniond q(rotation.matrix());

    // 规范化
    q.normalize();

    // 四元数格式：(w, x, y, z)
    return q;
}

CucumberDetectionResult SeaCucumberDetector::convertResult(
    const Detection& detection,
    const BoundingBox3D& bbox_3d,
    uint64_t timestamp_us) {

    CucumberDetectionResult result;
    result.valid = true;
    result.position = bbox_3d.center;
    result.quaternion = so3ToQuaternion(bbox_3d.rotation);
    result.confidence = detection.confidence;
    result.timestamp_us = timestamp_us;

    // 获取坐标轴信息（用于可视化）
    CoordinateAxes axes = PoseEstimator::getCoordinateAxes(bbox_3d.rotation);
    result.x_axis = axes.x_axis;
    result.y_axis = axes.y_axis;
    result.z_axis = axes.z_axis;

    return result;
}

// ============ 可视化和调试 ============

void SeaCucumberDetector::drawResults(
    cv::Mat& rgb_image,
    const std::vector<CucumberDetectionResult>& results,
    const std::vector<Detection>& detections,
    const Camera& camera,
    bool draw_3d) {

    // 绘制所有检测框
    for (const auto& detection : detections) {
        // 获取检测框坐标
        cv::Point top_left(detection.x_min, detection.y_min);
        cv::Point bottom_right(detection.x_max, detection.y_max);

        // 绘制矩形框（绿色）
        cv::rectangle(rgb_image, top_left, bottom_right, cv::Scalar(0, 255, 0), 2);
    }

    // 绘制检测结果（位姿和坐标轴）
    for (const auto& result : results) {
        if (!result.valid) continue;

        if (draw_3d) {
            drawCoordinateAxes(rgb_image, {result}, camera, 0.08f);
        }
    }
}



// ============ 3D-2D投影和绘制函数 ============

/**
 * @brief 将3D点投影到图像坐标系
 */
static cv::Point2f project3DToImage(const Vec3& pt_3d, const Mat33& K) {
    // K 是 3x3 内参矩阵
    Vec3 projected = K * pt_3d;
    cv::Point2f pt_2d(projected(0) / projected(2), projected(1) / projected(2));
    return pt_2d;
}

/**
 * @brief 绘制单条坐标轴箭头
 */
static void drawAxisArrow(cv::Mat& image, const Vec3& origin, const Vec3& axis_direction,
                         const Mat33& K, const cv::Scalar& color, float axis_length = 0.08f,
                         int thickness = 2) {
    // 计算轴的终点
    Vec3 axis_end = origin + axis_direction * axis_length;

    // 投影到图像坐标
    cv::Point2f pt_origin = project3DToImage(origin, K);
    cv::Point2f pt_end = project3DToImage(axis_end, K);

    // 检查点是否在图像范围内
    if (pt_origin.x < 0 || pt_origin.x >= image.cols ||
        pt_origin.y < 0 || pt_origin.y >= image.rows ||
        pt_end.x < 0 || pt_end.x >= image.cols ||
        pt_end.y < 0 || pt_end.y >= image.rows) {
        return;  // 超出图像范围，不绘制
    }

    // 绘制箭头
    cv::arrowedLine(image, pt_origin, pt_end, color, thickness, cv::LINE_AA, 0, 0.2);
}

void SeaCucumberDetector::drawCoordinateAxes(
    cv::Mat& rgb_image,
    const std::vector<CucumberDetectionResult>& results,
    const Camera& camera,
    float axis_length) {

    // 获取相机内参矩阵
    Mat33 K = camera.getRGBIntrinsicMatrix();

    for (const auto& result : results) {
        if (!result.valid) continue;

        // 绘制三条坐标轴（红-绿-蓝 对应 X-Y-Z）
        drawAxisArrow(rgb_image, result.position, result.x_axis, K,
                     cv::Scalar(0, 0, 255), axis_length, 2);     // X轴：红色
        drawAxisArrow(rgb_image, result.position, result.y_axis, K,
                     cv::Scalar(0, 255, 0), axis_length, 2);     // Y轴：绿色
        drawAxisArrow(rgb_image, result.position, result.z_axis, K,
                     cv::Scalar(255, 0, 0), axis_length, 2);     // Z轴：蓝色
    }
}


}  // namespace sea_cucumber_detect
