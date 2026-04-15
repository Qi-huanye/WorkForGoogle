#pragma once
#ifndef DETECT_POSE_ESTIMATOR_H
#define DETECT_POSE_ESTIMATOR_H

#include "sea_cucumber_detect/common_include.h"
#include "sea_cucumber_detect/frame.h"
#include "sea_cucumber_detect/camera.h"
#include "sea_cucumber_detect/pointcloud.h"
#include "sea_cucumber_detect/type.h"
#include "sea_cucumber_detect/type.h"

namespace sea_cucumber_detect {

struct CoordinateAxes;
struct Frame;
struct BoundingBox3D;

/**
 * @class PoseEstimator
 * @brief 海参位姿估计器
 *
 * 从检测框和深度图计算海参的 6D 位姿
 * 使用 PCA 主轴方法，无需 CAD 模型
 */
class PoseEstimator {
public:

    typedef std::shared_ptr<PoseEstimator> PoseEstimatorPtr;

    /**
     * @brief 构造函数
     *
     * @param outlier_radius 离群点去除的搜索半径（米）
     * @param outlier_min_neighbors 离群点去除的最少邻域点数
     * @param depth_filter_min 最小深度（米）
     * @param depth_filter_max 最大深度（米）
     */
    PoseEstimator(float outlier_radius = 0.05f,
                 int outlier_min_neighbors = 10,
                 float depth_filter_min = 0.0f,
                 float depth_filter_max = 10.0f)
        : outlier_radius_(outlier_radius),
          outlier_min_neighbors_(outlier_min_neighbors),
          depth_filter_min_(depth_filter_min),
          depth_filter_max_(depth_filter_max) {}

    /**
     * @brief 从 2D 检测框 + RGB-D 图像估计 6D 位姿
     *
     * 流程：
     * 1. 提取检测框内的点云
     * 2. 去除无效点（深度 = 0）
     * 3. 统计去噪（去除离群点）
     * 4. 计算重心 → 位置
     * 5. 计算 PCA 主轴 → 朝向
     * 6. 构造 SE3 (6D 位姿)
     *
     * @param frame 输入帧（包含 RGB-D 和点云）
     * @param detection 2D 检测框
     * @param camera 相机参数（用于坐标变换）
     * @return BoundingBox3D 3D 位姿和检测框
     */
    BoundingBox3D estimatePoseFromDetection(const Frame& frame,
                                           const Detection& detection,
                                           const Camera& camera);

    /**
     * @brief 从已提取的点云直接计算位姿
     *
     * @param cloud 经过清理的点云
     * @param detection 原始 2D 检测框（用于获取置信度和类别）
     * @param weights 每个点的权重（可选）
     * @return BoundingBox3D 3D 位姿和检测框
     */
    BoundingBox3D estimatePoseFromPointCloud(const PointCloud& cloud,
                                        const Detection& detection,
                                        const std::vector<float>* weights = nullptr) const;

    /**
     * @brief 设置离群点去除参数（半径法）
     *
     * @param radius 搜索半径（米）
     * @param min_neighbors 最少邻域点数
     */
    void setOutlierParams(float radius, int min_neighbors) {
        outlier_radius_ = radius;
        outlier_min_neighbors_ = min_neighbors;
    }

    /**
     * @brief 设置深度滤波范围
     *
     * @param min_depth 最小深度（米）
     * @param max_depth 最大深度（米）
     */
    void setDepthFilterRange(float min_depth, float max_depth) {
        depth_filter_min_ = min_depth;
        depth_filter_max_ = max_depth;
    }

    void setFusionRayWeight(double weight) {
        fusion_ray_weight_ = weight;
    }

    /**
     * @brief 设置位姿估计的最小点数
     *
     * @param min_points 最小点数
     */
    void setMinPointsForPoseEstimation(size_t min_points) {
        min_points_for_pose_estimation_ = min_points;
    }

    /**
     * @brief 设置体素下采样大小
     *
     * @param voxel_size 体素大小（米）
     */
    void setVoxelSize(float voxel_size) {
        voxel_size_ = voxel_size;
    }

    /**
     * @brief 从旋转矩阵获取坐标轴向量
     *
     * @param rotation SO3 旋转矩阵
     * @return CoordinateAxes 包含X,Y,Z轴方向的结构体
     */
    static CoordinateAxes getCoordinateAxes(const SO3& rotation);

private:
    // 参数
    float outlier_radius_;
    int outlier_min_neighbors_;
    float depth_filter_min_;
    float depth_filter_max_;
    double fusion_ray_weight_ = 0.5;
    size_t min_points_for_pose_estimation_ = 1500;  ///< 位姿估计最小点数
    float voxel_size_ = 0.005f;                      ///< 体素下采样大小（米）

    /**
     * @brief 从 Frame 和检测框提取点云
     */
    PointCloud extractPointCloudFromDetection(const Frame& frame,
                                             const Detection& detection,
                                             const Camera& camera);

    /**
     * @brief 计算旋转矩阵：使主轴作为 Z 轴
     */
    SO3 computeRotation(const std::vector<Vec3>& principal_axes) const;
};

}  // namespace sea_cucumber_detect

#endif  // DETECT_POSE_ESTIMATOR_H
