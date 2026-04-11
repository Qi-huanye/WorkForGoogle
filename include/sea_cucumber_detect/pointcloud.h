#pragma once
#ifndef DETECT_POINTCLOUD_H
#define DETECT_POINTCLOUD_H

#include "sea_cucumber_detect/common_include.h"
#include "sea_cucumber_detect/nanoflann.hpp"  // 用于 KD-Tree 实现

namespace sea_cucumber_detect {

/**
 * @class PointCloud
 * @brief 点云处理类
 *
 * 支持 PCA 主轴计算、重心计算、离群点去除等操作
 * 用于从深度图生成的点云进行位姿估计
 */
class PointCloud {
public:

    // 构建 KD-Tree 适配器
    struct PointCloudAdaptor {
        const std::vector<Vec3>& points;
        PointCloudAdaptor(const std::vector<Vec3>& pts) : points(pts) {}
        inline size_t kdtree_get_point_count() const { return points.size(); }
        inline double kdtree_get_pt(const size_t idx, const size_t dim) const {
            return points[idx](dim);
        }
        template <class BBOX> bool kdtree_get_bbox(BBOX&) const { return false; }
    };

    typedef nanoflann::KDTreeSingleIndexAdaptor<
        nanoflann::L2_Simple_Adaptor<double, PointCloudAdaptor>,
        PointCloudAdaptor,
        3
    > KDTree;

    typedef std::shared_ptr<PointCloud> PointCloudPtr;

    PointCloud() = default;
    explicit PointCloud(const std::vector<Vec3>& points) : points_(points) {}

    // ============ 点云操作 ============

    /**
     * @brief 添加单个 3D 点
     *
     * @param pt 点的坐标 (Vec3)
     */
    void addPoint(const Vec3& pt) {
        points_.push_back(pt);
    }

    /**
     * @brief 批量添加点
     *
     * @param pts 点的向量
     */
    void addPoints(const std::vector<Vec3>& pts) {
        points_.insert(points_.end(), pts.begin(), pts.end());
    }

    /**
     * @brief 从 OpenCV 格式点云添加
     *
     * @param pts OpenCV 的 cv::Point3f 向量
     */
    void addPoints(const std::vector<cv::Point3f>& pts) {
        for (const auto& p : pts) {
            points_.push_back(Vec3(p.x, p.y, p.z));
        }
    }

    /**
     * @brief 清空所有点
     */
    void clear() {
        points_.clear();
    }

    /**
     * @brief 获取点的数量
     */
    size_t size() const { return points_.size(); }

    /**
     * @brief 检查是否为空
     */
    bool empty() const { return points_.empty(); }

    /**
     * @brief 获取所有点
     */
    const std::vector<Vec3>& getPoints() const { return points_; }

    /**
     * @brief 导出为 OpenCV 格式
     */
    std::vector<cv::Point3f> getPointsCV() const {
        std::vector<cv::Point3f> result;
        for (const auto& p : points_) {
            result.push_back(cv::Point3f(p(0), p(1), p(2)));
        }
        return result;
    }

    // ============ 统计方法 ============

    /**
     * @brief 计算点云重心（均值）
     *
     * @return Vec3 重心坐标
     * @throws std::runtime_error 如果点云为空
     */
    Vec3 getCentroid() const;

    /**
     * @brief 计算协方差矩阵
     *
     * 返回 3×3 的协方差矩阵，用于 PCA
     *
     * @return Mat33 协方差矩阵
     */
    Mat33 getCovariance() const;

    /**
     * @brief 计算 PCA 的所有主轴（3个特征向量）
     *
     * 按特征值降序排列：
     * - axes[0]: 最大特征值对应的方向（主轴）
     * - axes[1]: 次主轴
     * - axes[2]: 最小特征值对应的方向
     *
     * @return std::vector<Vec3> 3 个正交的主轴方向
     */
    std::vector<Vec3> getPrincipalAxes() const;

    /**
     * @brief 计算主轴方向（最大特征向量）
     *
     * 这是物体的"长轴"方向，可用作朝向估计
     *
     * @return Vec3 单位向量，表示主轴方向
     */
    Vec3 getPrincipalAxis() const {
        auto axes = getPrincipalAxes();
        return axes.empty() ? Vec3::Zero() : axes[0];
    }

    /**
     * @brief 计算物体沿主轴方向的长度
     *
     * 将所有点投影到主轴上，返回投影范围
     *
     * @param axis 投影轴方向（通常是 getPrincipalAxis()）
     * @return float 沿轴方向的长度（米）
     */
    float getSize(const Vec3& axis) const;

    /**
     * @brief 计算物体的三个维度
     *
     * 沿三个主轴方向计算长度：[length, width, height]
     *
     * @return std::array<float, 3> [长, 宽, 高]
     */
    std::array<float, 3> getDimensions() const;

    /**
     * @brief 计算点云的包围盒（AABB）
     *
     * @return struct { Vec3 min; Vec3 max; } 最小和最大坐标
     */
    struct AABB {
        Vec3 min, max;
    };
    AABB getAABB() const;

    // ============ 点云处理 ============

    /**
     * @brief 统计离群点去除
     *
     * 基于 Statistical Outlier Removal：
     * 1. 对每个点，计算其距离最近的 K 个邻居的平均距离
     * 2. 计算所有平均距离的均值和标准差
     * 3. 去除那些平均距离超过 (mean + std_dev_mul * sigma) 的点
     *
     * @param k 近邻数量（默认 20）
     * @param std_dev_mul 标准差倍数（默认 2.0，即 2-sigma）
     * @return PointCloud 去噪后的点云（返回新对象）
     */
    PointCloud removeOutliers(int k = 20, float std_dev_mul = 2.0f) const;

    /**
     * @brief 半径内离群点去除
     *
     * 对每个点，如果其半径 r 内的邻居数少于 min_neighbors，则认为是离群点
     *
     * @param radius 搜索半径（米）
     * @param min_neighbors 最少邻域点数
     * @return PointCloud 去噪后的点云（返回新对象）
     */
    PointCloud removeOutliersRadius(float radius, int min_neighbors) const;

    /**
     * @brief 深度范围滤波
     *
     * 保留深度在 [min_z, max_z] 范围内的点
     *
     * @param min_z 最小深度（米）
     * @param max_z 最大深度（米）
     * @return PointCloud 滤波后的点云（返回新对象）
     */
    PointCloud filterByDepth(float min_z, float max_z) const;

    /**
     * @brief 体素下采样
     *
     * 将点云分成边长为 voxel_size 的立方体，每个立方体内保留一个点
     * 用于减少计算量
     *
     * @param voxel_size 体素大小（米）
     * @return PointCloud 下采样后的点云（返回新对象）
     */
    PointCloud voxelDownsample(float voxel_size) const;

        // ============ 加权统计方法 ============
    Vec3 getWeightedCentroid(const std::vector<float>& weights) const;
    Mat33 getWeightedCovariance(const std::vector<float>& weights) const;
    Vec3 getWeightedPrincipalAxis(const std::vector<float>& weights) const;

private:
    std::vector<Vec3> points_;
};

}  // namespace sea_cucumber_detect

#endif  // DETECT_POINTCLOUD_H
