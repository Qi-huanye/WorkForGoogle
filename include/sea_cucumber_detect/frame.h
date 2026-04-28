#ifndef DETECT_FRAME_H
#define DETECT_FRAME_H

#include "sea_cucumber_detect/common_include.h"
#include "sea_cucumber_detect/camera.h"
#include "sea_cucumber_detect/type.h"
#include "sea_cucumber_detect/pose_estimator.h"
#include <librealsense2/rs.hpp>
#include <sl/Camera.hpp>

namespace sea_cucumber_detect {

// 前向声明，避免循环包含
struct BoundingBox3D;

/**
 * @struct Frame
 * @brief 单帧图像数据结构
 *
 * 存储RGB-D帧数据，包括图像、时间戳、位姿、特征点等信息
 * 支持点云生成和检测结果存储
 */
struct Frame {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    typedef std::shared_ptr<Frame> FramePtr;

    // ============ 帧标识 ============
    unsigned long id_ = 0;                      ///< 帧的全局唯一ID
    uint32_t frame_sequence_number_ = 0;        ///< 帧序列号（设备编号）

    // ============ 时间戳和对齐信息 ============
    uint64_t timestamp_us = 0;                  ///< RGB帧时间戳（微秒）
    uint64_t depth_timestamp_us_ = 0;           ///< 深度帧时间戳（微秒）
    bool is_rgb_depth_aligned_ = false;         ///< RGB-Depth是否时间同步/空间对齐

    // ============ 曝光时间 ============
    float rgb_exposure_us_ = 0;                 ///< RGB曝光时间（微秒）
    float depth_exposure_us_ = 0;               ///< 深度曝光时间（微秒）

    // ============ 图像数据 ============
    cv::Mat rgb_img_;                           ///< RGB图像 (CV_8UC3 BGR格式)
    cv::Mat depth_img_;                         ///< 深度图 (通常 CV_16UC1, 单位mm)

    // ============ 点云数据（缓存） ============
    bool pointcloud_computed_ = false;          ///< 点云是否已计算
    cv::Mat xyz_image_;                         ///< 点云图像 (H×W, CV_32FC3)

    // ============ 检测结果 ============
    std::vector<Detection> detections_;         ///< 该帧的YOLOv8检测结果（2D）
    std::vector<BoundingBox3D> objects_3d_;     ///< 该帧的3D检测框和位姿

    // ============ 构造函数 ============

    /**
     * @brief 默认构造函数
     */
    Frame();

    /**
     * @brief 参数构造函数
     *
     * @param id 帧ID
     * @param timestamp_us 时间戳（微秒）
     * @param rgb_img RGB图像
     * @param depth_img 深度图
     */
    Frame(long id, uint64_t timestamp_us,
          const Mat& rgb_img, const Mat& depth_img);

    // ============ 静态工厂方法 ============

    /**
     * @brief 创建新帧（兼容旧版本）
     *
     * @return FramePtr 新帧的智能指针
     */
    static FramePtr CreateFrame();

    /**
     * @brief 从原始数据创建帧（推荐）
     *
     * @param id 帧ID
     * @param timestamp_us 时间戳（微秒）
     * @param rgb_img RGB图像
     * @param depth_img 深度图
     * @param camera 相机模型（用于点云计算）
     * @param is_aligned 是否RGB-Depth已对齐
     * @return FramePtr 新帧的智能指针
     */
    static FramePtr CreateFrame(long id,
                               uint64_t timestamp_us,
                               const cv::Mat& rgb_img,
                               const cv::Mat& depth_img,
                               const Camera& camera,
                               bool is_aligned = false);

    /**
     * @brief 从 RealSense 深度帧创建新帧
     *
     * 使用 librealsense 官方 pointcloud 接口生成点云，
     * 但仍将结果缓存为项目内部使用的 cv::Mat (CV_32FC3) 格式。
     *
     * @param id 帧ID
     * @param timestamp_us 时间戳（微秒）
     * @param rgb_img RGB图像
     * @param depth_img 深度图（保留给后续接口使用）
     * @param depth_frame RealSense 深度帧
     * @param camera 相机模型
     * @param is_aligned 是否RGB-Depth已对齐
     * @return FramePtr 新帧的智能指针
     */
    static FramePtr CreateFrame(long id,
                               uint64_t timestamp_us,
                               const cv::Mat& rgb_img,
                               const cv::Mat& depth_img,
                               const rs2::depth_frame& depth_frame,
                               const Camera& camera,
                               bool is_aligned = false);

    static FramePtr CreateFrame(long id,
                           uint64_t timestamp_us,
                           const cv::Mat& rgb_img,
                           const cv::Mat& depth_img,
                           const sl::Mat& zed_xyz,        // ZED 点云数据
                           const Camera& camera,
                           bool is_aligned = false);

    // ============ 点云处理 ============

    /**
     * @brief 计算点云（将深度图转换为3D点云）
     *
     * 关键方法：根据深度图和相机内参生成点云数据
     * 结果存储在 xyz_image_ 中，每个像素对应一个3D点 (CV_32FC3)
     *
     * @param camera 相机模型（包含内参）
     * @return bool 计算是否成功
     */
    bool computePointCloud(const Camera& camera);

    /**
     * @brief 使用 RealSense 官方 pointcloud API 计算点云
     *
     * 内部调用 rs2::pointcloud / rs2::points，
     * 最终仍写入 xyz_image_ (CV_32FC3)，保持后续接口不变。
     *
     * @param depth_frame RealSense 深度帧
     * @param camera 相机模型（用于有效深度过滤）
     * @return bool 计算是否成功
     */
    bool computePointCloud(const rs2::depth_frame& depth_frame, const Camera& camera);

    /**
     * @brief 获取指定像素的3D点
     *
     * @param x 像素x坐标
     * @param y 像素y坐标
     * @param point_out 输出的3D点（相机坐标）
     * @return bool 获取是否成功
     */
    bool getPoint3D(int x, int y, Vec3& point_out) const;

    /**
     * @brief 导出所有有效3D点为向量（Eigen格式）
     *
     * @return std::vector<Vec3> 所有有效的3D点
     */
    std::vector<Vec3> getPointCloud() const;

    /**
     * @brief 导出所有有效3D点为向量（OpenCV格式）
     *
     * @return std::vector<cv::Point3f> 所有有效的3D点
     */
    std::vector<cv::Point3f> getPointCloudCV() const;

    /**
     * @brief 清理点云缓存
     */
    void clearPointCloudCache();

    // ============ 深度图操作 ============

    /**
     * @brief 检查指定像素的深度是否有效
     *
     * @param x 像素x坐标
     * @param y 像素y坐标
     * @return bool 深度是否有效（>0）
     */
    bool isDepthValid(int x, int y) const;

    /**
     * @brief 获取指定像素的深度值（米）
     *
     * @param x 像素x坐标
     * @param y 像素y坐标
     * @param camera 相机模型（用于深度缩放）
     * @return float 深度值（米），若无效返回-1
     */
    float getDepth(int x, int y, const Camera& camera) const;

    /**
     * @brief 设置指定像素的深度值（米）
     *
     * @param x 像素x坐标
     * @param y 像素y坐标
     * @param depth_value 深度值（米）
     * @param camera 相机模型（用于转换为原始格式）
     */
    void setDepth(int x, int y, float depth_value, const Camera& camera);

    // ============ 检测结果 ============

    /**
     * @brief 设置该帧的 2D 检测结果
     *
     * @param detections 检测框数组
     */
    void setDetections(const std::vector<Detection>& detections) {
        detections_ = detections;
    }

    /**
     * @brief 获取该帧的 2D 检测结果
     *
     * @return const std::vector<Detection>& 检测框数组
     */
    const std::vector<Detection>& getDetections() const {
        return detections_;
    }

    /**
     * @brief 获取检测结果数量
     *
     * @return size_t 检测框数
     */
    size_t getDetectionCount() const {
        return detections_.size();
    }

    /**
     * @brief 设置该帧的 3D 检测结果和位姿
     *
     * @param objects_3d 3D 检测框和位姿数组
     */
    void setObjects3D(const std::vector<BoundingBox3D>& objects_3d) {
        objects_3d_ = objects_3d;
    }

    /**
     * @brief 获取该帧的 3D 检测结果和位姿
     *
     * @return const std::vector<BoundingBox3D>& 3D 检测框数组
     */
    const std::vector<BoundingBox3D>& getObjects3D() const {
        return objects_3d_;
    }

    /**
     * @brief 获取 3D 检测结果数量
     *
     * @return size_t 3D 检测框数
     */
    size_t getObject3DCount() const {
        return objects_3d_.size();
    }

    // ============ 数据验证与管理 ============

    /**
     * @brief 验证帧数据的有效性
     *
     * @return bool 是否所有关键数据都有效
     */
    bool validate() const;

    /**
     * @brief 计算帧数据占用的内存大小
     *
     * @return size_t 内存字节数
     */
    size_t getMemorySize() const;

    /**
     * @brief 清理所有缓存数据（保留原始图像）
     */
    void clearCache();

    /**
     * @brief 完全清理所有数据
     */
    void clearAll();

};  // struct Frame

}  // namespace sea_cucumber_detect

#endif  // DETECT_FRAME_H