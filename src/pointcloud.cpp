#include "sea_cucumber_detect/pointcloud.h"
#include "sea_cucumber_detect/nanoflann.hpp"

namespace sea_cucumber_detect {

// ============ KD-Tree 适配器 ============
struct PointCloudAdaptor {
    const std::vector<Vec3>& points;
    PointCloudAdaptor(const std::vector<Vec3>& pts) : points(pts) {}

    inline size_t kdtree_get_point_count() const { return points.size(); }
    inline double kdtree_get_pt(const size_t idx, const size_t dim) const {
        return points[idx](dim);
    }
    template <class BBOX>
    bool kdtree_get_bbox(BBOX&) const { return false; }
};

// ============ 基本统计方法 ============
Vec3 PointCloud::getCentroid() const {
    if (points_.empty()) {
        LOG(ERROR) << "Cannot compute centroid of empty point cloud";
        return Vec3::Zero();
    }
    Vec3 sum = Vec3::Zero();
    for (const auto& pt : points_) sum += pt;
    return sum / static_cast<double>(points_.size());
}

Mat33 PointCloud::getCovariance() const {
    if (points_.size() < 2) {
        LOG(ERROR) << "Need at least 2 points to compute covariance";
        return Mat33::Zero();
    }
    Vec3 centroid = getCentroid();
    Mat33 cov = Mat33::Zero();
    for (const auto& pt : points_) {
        Vec3 p = pt - centroid;
        cov += p * p.transpose();
    }
    cov /= static_cast<double>(points_.size());
    return cov;
}

std::vector<Vec3> PointCloud::getPrincipalAxes() const {
    if (points_.size() < 3) {
        LOG(ERROR) << "Need at least 3 points for PCA";
        return {Vec3::UnitX(), Vec3::UnitY(), Vec3::UnitZ()};
    }
    Mat33 cov = getCovariance();
    Eigen::SelfAdjointEigenSolver<Mat33> solver(cov);
    if (solver.info() != Eigen::Success) {
        LOG(ERROR) << "Eigenvalue decomposition failed";
        return {Vec3::UnitX(), Vec3::UnitY(), Vec3::UnitZ()};
    }
    std::vector<Vec3> axes(3);
    axes[0] = solver.eigenvectors().col(2);
    axes[1] = solver.eigenvectors().col(1);
    axes[2] = solver.eigenvectors().col(0);
    return axes;
}

float PointCloud::getSize(const Vec3& axis) const {
    if (points_.empty()) return 0.0f;
    float min_proj = std::numeric_limits<float>::max();
    float max_proj = std::numeric_limits<float>::lowest();
    for (const auto& pt : points_) {
        float proj = pt.dot(axis);
        min_proj = std::min(min_proj, proj);
        max_proj = std::max(max_proj, proj);
    }
    return max_proj - min_proj;
}

std::array<float, 3> PointCloud::getDimensions() const {
    if (points_.size() < 3) return {0.0f, 0.0f, 0.0f};
    auto axes = getPrincipalAxes();
    return {getSize(axes[0]), getSize(axes[1]), getSize(axes[2])};
}

PointCloud::AABB PointCloud::getAABB() const {
    AABB aabb;
    aabb.min = Vec3::Constant(std::numeric_limits<double>::max());
    aabb.max = Vec3::Constant(std::numeric_limits<double>::lowest());
    for (const auto& pt : points_) {
        aabb.min = aabb.min.cwiseMin(pt);
        aabb.max = aabb.max.cwiseMax(pt);
    }
    return aabb;
}

// ============ 点云处理方法 ============
PointCloud PointCloud::removeOutliers(int k, float std_dev_mul) const {
    if (points_.size() < k + 1) {
        LOG(WARNING) << "Point cloud size (" << points_.size() << ") < k+1 (" << k+1 << "), returning unchanged";
        return *this;
    }
    std::vector<float> mean_distances(points_.size());
    for (size_t i = 0; i < points_.size(); ++i) {
        std::vector<std::pair<float, size_t>> distances;
        for (size_t j = 0; j < points_.size(); ++j) {
            if (i != j) distances.push_back({(points_[i] - points_[j]).norm(), j});
        }
        std::partial_sort(distances.begin(), distances.begin() + k, distances.end());
        float sum_dist = 0.0f;
        for (int idx = 0; idx < k; ++idx) sum_dist += distances[idx].first;
        mean_distances[i] = sum_dist / k;
    }
    float mean = std::accumulate(mean_distances.begin(), mean_distances.end(), 0.0f) / mean_distances.size();
    float variance = 0.0f;
    for (float md : mean_distances) variance += (md - mean) * (md - mean);
    variance /= mean_distances.size();
    float std_dev = std::sqrt(variance);
    float threshold = mean + std_dev_mul * std_dev;
    PointCloud filtered;
    for (size_t i = 0; i < points_.size(); ++i)
        if (mean_distances[i] < threshold) filtered.addPoint(points_[i]);
    LOG(INFO) << "Statistical outlier removal: " << points_.size() << " -> " << filtered.size();
    return filtered;
}

PointCloud PointCloud::removeOutliersRadius(float radius, int min_neighbors) const {
    if (points_.size() < 2) return *this;

    // ========== 新增：点数过多时自动跳过，防止卡死 ==========
    const size_t MAX_POINTS_FOR_KD_TREE = 3000;
    if (points_.size() > MAX_POINTS_FOR_KD_TREE) {
        LOG(WARNING) << "Point cloud too large (" << points_.size() 
                     << "), skipping radius outlier removal to avoid performance issues";
        return *this;
    }
    auto start = std::chrono::high_resolution_clock::now();

    PointCloudAdaptor adaptor(points_);
    // 使用稍大的 leaf_max_size 加快构建，对搜索精度影响很小
    KDTree tree(3, adaptor, nanoflann::KDTreeSingleIndexAdaptorParams(32));
    tree.buildIndex();

    PointCloud filtered;
    std::vector<nanoflann::ResultItem<uint32_t, double>> ret_matches;
    // 预分配空间，减少动态分配
    ret_matches.reserve(128);

    for (size_t i = 0; i < points_.size(); ++i) {
        const double query_pt[3] = { points_[i](0), points_[i](1), points_[i](2) };
        const size_t nFound = tree.radiusSearch(
            query_pt,
            static_cast<double>(radius),
            ret_matches,
            nanoflann::SearchParameters()
        );
        if (nFound >= static_cast<size_t>(min_neighbors)) {
            filtered.addPoint(points_[i]);
        }
    }
        auto end = std::chrono::high_resolution_clock::now();
    double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();

    return filtered;
}

PointCloud PointCloud::filterByDepth(float min_z, float max_z) const {
    PointCloud filtered;
    for (const auto& pt : points_)
        if (pt(2) >= min_z && pt(2) <= max_z) filtered.addPoint(pt);
    return filtered;
}

PointCloud PointCloud::voxelDownsample(float voxel_size) const {
    if (points_.empty() || voxel_size <= 0) return *this;
    std::map<std::array<int, 3>, std::vector<Vec3>> voxels;
    for (const auto& pt : points_) {
        int vx = static_cast<int>(std::floor(pt(0) / voxel_size));
        int vy = static_cast<int>(std::floor(pt(1) / voxel_size));
        int vz = static_cast<int>(std::floor(pt(2) / voxel_size));
        voxels[{vx, vy, vz}].push_back(pt);
    }
    PointCloud downsampled;
    for (const auto& [_, pts_in_voxel] : voxels) {
        Vec3 center = Vec3::Zero();
        for (const auto& pt : pts_in_voxel) center += pt;
        center /= static_cast<double>(pts_in_voxel.size());
        downsampled.addPoint(center);
    }
    return downsampled;
}

Vec3 PointCloud::getWeightedCentroid(const std::vector<float>& weights) const {
    if (points_.empty() || weights.size() != points_.size()) {
        LOG(ERROR) << "Invalid input for weighted centroid";
        return getCentroid();
    }
    double sum_w = 0.0;
    Vec3 weighted_sum = Vec3::Zero();
    for (size_t i = 0; i < points_.size(); ++i) {
        weighted_sum += weights[i] * points_[i];
        sum_w += weights[i];
    }
    if (sum_w < 1e-6) {
        LOG(WARNING) << "Sum of weights near zero, using unweighted centroid";
        return getCentroid();
    }
    return weighted_sum / sum_w;
}

Mat33 PointCloud::getWeightedCovariance(const std::vector<float>& weights) const {
    if (points_.size() < 2 || weights.size() != points_.size()) {
        LOG(ERROR) << "Insufficient points or weight size mismatch for weighted covariance";
        return getCovariance();
    }
    Vec3 centroid = getWeightedCentroid(weights);
    double sum_w = 0.0;
    Mat33 cov = Mat33::Zero();
    for (size_t i = 0; i < points_.size(); ++i) {
        Vec3 p = points_[i] - centroid;
        cov += weights[i] * (p * p.transpose());
        sum_w += weights[i];
    }
    if (sum_w < 1e-6) {
        LOG(WARNING) << "Sum of weights near zero, using unweighted covariance";
        return getCovariance();
    }
    cov /= sum_w;
    return cov;
}

Vec3 PointCloud::getWeightedPrincipalAxis(const std::vector<float>& weights) const {
    if (points_.size() < 3) {
        LOG(ERROR) << "Need at least 3 points for weighted PCA";
        return getPrincipalAxis();
    }
    Mat33 cov = getWeightedCovariance(weights);
    Eigen::SelfAdjointEigenSolver<Mat33> solver(cov);
    if (solver.info() != Eigen::Success) {
        LOG(ERROR) << "Weighted PCA eigenvalue decomposition failed";
        return getPrincipalAxis();
    }
    return solver.eigenvectors().col(2);
}

} // namespace sea_cucumber_detect