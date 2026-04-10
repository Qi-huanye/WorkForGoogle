#pragma once
#ifndef DETECT_SEA_CUCUMBER_H
#define DETECT_SEA_CUCUMBER_H

#include "sea_cucumber_detect/common_include.h"
#include "sea_cucumber_detect/frame.h"
#include "sea_cucumber_detect/camera.h"
#include "sea_cucumber_detect/detector.h"
#include "sea_cucumber_detect/pose_estimator.h"
#include "sea_cucumber_detect/pointcloud.h"
#include "sea_cucumber_detect/type.h"
#include <Eigen/Geometry>  // 添加 Eigen 四元数支持

namespace sea_cucumber_detect {

/**
 * @struct CucumberDetectionResult
 * @brief 海参检测和位姿估计的完整结果
 *
 * 包含单个海参的位置、姿态和置信度
 * 用于传递给机械臂控制系统
 */
struct CucumberDetectionResult {
    bool valid = false;                  ///< 结果是否有效
    Vec3 position;                       ///< 海参中心位置（米，相机坐标系）
    Eigen::Quaterniond quaternion;       ///< 海参姿态四元数 (w, x, y, z)
    double confidence = 0.0;             ///< 检测置信度 [0, 1]
    uint64_t timestamp_us = 0;           ///< 时间戳（微秒）

    // ============ 坐标系信息（用于可视化）============
    Vec3 x_axis = Vec3::Zero();          ///< X轴方向（相机坐标系）
    Vec3 y_axis = Vec3::Zero();          ///< Y轴方向（相机坐标系）
    Vec3 z_axis = Vec3::Zero();          ///< Z轴方向（相机坐标系）

    /**
     * @brief 转换为字符串（用于日志）
     */
    std::string toString() const {
        std::ostringstream oss;
        oss << "CucumberResult [pos=(" << position(0) << "," << position(1) << "," << position(2)
            << "), quat=(" << quaternion.w() << "," << quaternion.x() << "," << quaternion.y()
            << "," << quaternion.z() << "), conf=" << confidence << "]";
        return oss.str();
    }
};

/**
 * @class SeaCucumberDetector
 * @brief 海参检测和位姿估计的集成系统
 *
 * 完整工作流：
 * 1. 输入 RGB-D 单帧图像
 * 2. 使用 TensorRT 引擎进行 YOLO11 检测
 * 3. 从检测框提取点云
 * 4. 使用 PCA 主轴方法估计 6D 位姿
 * 5. 转换为四元数并输出给机械臂
 *
 * 设计理念：
 * - 单帧处理，保证实时性（≈50ms 延迟）
 * - 模块化设计，支持参数调整
 * - 可视化和调试接口
 */
class SeaCucumberDetector {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    typedef std::shared_ptr<SeaCucumberDetector> SeaCucumberDetectorPtr;

    /**
     * @brief 默认构造函数
     */
    SeaCucumberDetector();

    /**
     * @brief 参数构造函数
     *
     * @param engine_path TensorRT 引擎文件路径（.engine）
     * @param camera 相机模型（RGB-D 内外参）
     */
    SeaCucumberDetector(const std::string& engine_path,
                       const Camera& camera);

    /**
     * @brief 析构函数
     */
    ~SeaCucumberDetector() = default;

    // ============ 初始化与配置 ============

    /**
     * @brief 初始化检测器
     *
     * @param engine_path TensorRT 引擎路径
     * @param camera 相机模型
     * @return bool 初始化是否成功
     */
    bool initialize(const std::string& engine_path,
                   const Camera& camera);

    /**
     * @brief 检查初始化状态
     *
     * @return bool 是否已初始化
     */
    bool isInitialized() const { return initialized_; }

    /**
     * @brief 获取当前相机
     *
     * @return const Camera& 相机模型引用
     */
    const Camera& getCamera() const { return camera_; }

    /**
     * @brief 更新相机参数
     *
     * @param camera 新的相机模型
     */
    void setCamera(const Camera& camera) { camera_ = camera; }

    // ============ 检测参数 ============

    /**
     * @brief 设置 YOLO 检测参数
     *
     * @param conf_threshold 置信度阈值 [0, 1]
     * @param iou_threshold NMS 的 IoU 阈值 [0, 1]
     */
    void setDetectionParams(float conf_threshold = 0.5f,
                           float iou_threshold = 0.45f) {
        confidence_threshold_ = conf_threshold;
        iou_threshold_ = iou_threshold;
    }

    /**
     * @brief 设置点云处理参数
     *
     * @param outlier_radius 离群点去除的搜索半径（米）
     * @param min_neighbors 离群点去除的最少邻域点数
     */
    void setPointCloudParams(float outlier_radius = 0.02f,
                            int min_neighbors = 5) {
        pose_estimator_.setOutlierParams(outlier_radius, min_neighbors);
    }

    /**
     * @brief 设置深度有效范围
     *
     * @param min_depth 最小深度（米）
     * @param max_depth 最大深度（米）
     */
    void setDepthRange(float min_depth = 0.3f,
                      float max_depth = 10.0f) {
        camera_.setDepthRange(min_depth, max_depth);
        pose_estimator_.setDepthFilterRange(min_depth, max_depth);
    }

    /**
     * @brief 启用/禁用详细日志
     *
     * @param verbose 是否打印详细信息
     */
    void setVerbose(bool verbose) {
        verbose_ = verbose;
        pose_estimator_.setVerbose(verbose);
    }

    // ============ 核心处理管道 ============

    /**
     * @brief 处理单帧 RGB-D 图像，返回最优海参的位姿
     *
     * 完整工作流：
     * 1. 创建 Frame 对象并计算点云
     * 2. 运行 YOLO11 检测
     * 3. 按置信度筛选检测结果
     * 4. 对每个检测框估计 6D 位姿
     * 5. 选择置信度最高的结果
     * 6. 转换为四元数输出
     *
     * @param rgb_image RGB 图像 (CV_8UC3, BGR)
     * @param depth_image 深度图 (CV_16UC1, 单位 mm)
     * @param timestamp_us 时间戳（微秒，可选）
     * @return CucumberDetectionResult 最优海参的位姿结果
     */
    CucumberDetectionResult processFrame(const cv::Mat& rgb_image,
                                         const cv::Mat& depth_image,
                                         uint64_t timestamp_us = 0);

    /**
     * @brief 处理单帧，返回所有检测到的海参
     *
     * 与 processFrame 类似，但返回**所有**检测结果而非只有最优的
     * 用于多目标抓取或调试
     *
     * @param rgb_image RGB 图像
     * @param depth_image 深度图
     * @param timestamp_us 时间戳
     * @return std::vector<CucumberDetectionResult> 所有海参的检测结果
     */
    std::vector<CucumberDetectionResult> processFrameMultiple(
        const cv::Mat& rgb_image,
        const cv::Mat& depth_image,
        uint64_t timestamp_us = 0);

    /**
     * @brief 批量处理多帧（用于视频流）
     *
     * @param frames Frame 对象的向量
     * @return std::vector<CucumberDetectionResult> 对应每帧的最优结果
     */
    std::vector<CucumberDetectionResult> processFrames(
        const std::vector<Frame::FramePtr>& frames);

    // ============ 调试和可视化 ============

    /**
     * @brief 获取最后一帧的处理结果（调试用）
     *
     * @return const Frame& 最后处理的帧
     */
    const Frame& getLastFrame() const { return last_frame_; }

    /**
     * @brief 在 RGB 图像上绘制检测框和位姿
     *
     * @param rgb_image RGB 图像（会被修改）
     * @param results 检测结果向量
     * @param draw_3d 是否绘制 3D 位姿坐标系（可选，需额外计算）
     */
    static void drawResults(cv::Mat& rgb_image,
                           const std::vector<CucumberDetectionResult>& results,
                           bool draw_3d = false);

    /**
     * @brief 在 RGB 图像上绘制坐标轴箭头
     *
     * @param rgb_image RGB 图像（会被修改）
     * @param results 检测结果向量（包含坐标轴信息）
     * @param camera 相机模型（用于投影）
     * @param axis_length 坐标轴长度（米，默认0.08m）
     */
    static void drawCoordinateAxes(cv::Mat& rgb_image,
                                  const std::vector<CucumberDetectionResult>& results,
                                  const Camera& camera,
                                  float axis_length = 0.08f);

    // ============ 统计信息 ============

    /**
     * @brief 重置统计计数器
     */
    void resetStatistics() {
        total_frames_ = 0;
        total_detections_ = 0;
        total_time_ms_ = 0.0;
    }

private:
    // ============ 状态 ============
    bool initialized_ = false;              ///< 是否已初始化
    bool verbose_ = false;                  ///< 是否打印详细日志

    // ============ 核心模块 ============
    Camera camera_;                         ///< 相机模型
    std::unique_ptr<TensorRTInference> detector_;  ///< TensorRT 推理引擎
    PoseEstimator pose_estimator_;          ///< 位姿估计器

    // ============ 检测参数 ============
    float confidence_threshold_ = 0.5f;     ///< YOLO 置信度阈值
    float iou_threshold_ = 0.45f;           ///< NMS IoU 阈值

    // ============ 缓存 ============
    Frame last_frame_;                      ///< 最后处理的帧
    std::vector<Detection> last_detections_; ///< 最后的 2D 检测结果
    std::vector<BoundingBox3D> last_poses_; ///< 最后的 3D 位姿结果

    // ============ 统计 ============
    size_t total_frames_ = 0;               ///< 处理的总帧数
    size_t total_detections_ = 0;           ///< 总检测数量
    double total_time_ms_ = 0.0;            ///< 总处理时间（毫秒）

    // ============ 内部方法 ============

    /**
     * @brief 运行 YOLO 检测并返回 2D 检测框
     *
     * @param frame 输入帧
     * @return std::vector<Detection> 检测框列表
     */
    std::vector<Detection> detectYOLO(const Frame& frame);

    /**
     * @brief 从检测框估计所有海参的 3D 位姿
     *
     * @param frame 输入帧
     * @param detections 2D 检测框
     * @return std::vector<BoundingBox3D> 3D 位姿列表
     */
    std::vector<BoundingBox3D> estimatePoses(
        const Frame& frame,
        const std::vector<Detection>& detections);

    /**
     * @brief 将 SO3 旋转矩阵转为四元数
     *
     * @param rotation SO3 旋转矩阵
     * @return Quaternion 四元数 (w, x, y, z)
     */
    static Eigen::Quaterniond so3ToQuaternion(const SO3& rotation);

    /**
     * @brief 将检测结果转换为可输出的格式
     *
     * @param detection 2D 检测框
     * @param bbox_3d 3D 位姿
     * @param timestamp_us 时间戳
     * @return CucumberDetectionResult 最终结果
     */
    static CucumberDetectionResult convertResult(
        const Detection& detection,
        const BoundingBox3D& bbox_3d,
        uint64_t timestamp_us);
};

}  // namespace sea_cucumber_detect

#endif  // DETECT_SEA_CUCUMBER_H
