#include "sea_cucumber_detect/pose_estimator.h"

namespace sea_cucumber_detect {

PointCloud PoseEstimator::extractPointCloudFromDetection(const Frame& frame,
                                                        const Detection& detection,
                                                        const Camera& camera) {
    PointCloud cloud;

    if (frame.xyz_image_.empty()) {
        LOG(ERROR) << "Frame point cloud not computed!";
        return cloud;
    }

    const IntrinsicParams& depth_intrinsics = camera.getDepthIntrinsics();

    // 遍历检测框内的所有像素
    for (int y = detection.y_min; y <= detection.y_max; ++y) {
        for (int x = detection.x_min; x <= detection.x_max; ++x) {
            // 检查坐标范围
            if (x < 0 || x >= frame.xyz_image_.cols || y < 0 || y >= frame.xyz_image_.rows) {
                continue;
            }

            // 获取点云中的 3D 点
            cv::Vec3f pt_cv = frame.xyz_image_.at<cv::Vec3f>(y, x);

            // 检查是否为有效点（非 NaN）
            if (std::isnan(pt_cv[0]) || std::isnan(pt_cv[1]) || std::isnan(pt_cv[2])) {
                continue;
            }

            Vec3 pt(pt_cv[0], pt_cv[1], pt_cv[2]);

            // 应用深度滤波
            if (pt(2) < depth_filter_min_ || pt(2) > depth_filter_max_) {
                continue;
            }

            cloud.addPoint(pt);
        }
    }

    return cloud;
}

SO3 PoseEstimator::computeRotation(const Vec3& principal_axis) const {
    // 主轴作为 Z 轴
    Vec3 z_axis = principal_axis.normalized();

    // 固定参考方向：相机坐标系的 X 轴
    // 这样保证同一海参每次检测得到相同的四元数
    Vec3 reference_direction = Vec3::UnitX();

    // 将参考方向投影到垂直于 Z 轴的平面上
    Vec3 x_axis = reference_direction - z_axis * z_axis.dot(reference_direction);

    // 如果投影后向量过小（Z轴接近平行于参考方向），使用备用方向
    if (x_axis.norm() < 0.1) {
        reference_direction = Vec3::UnitY();
        x_axis = reference_direction - z_axis * z_axis.dot(reference_direction);
    }

    x_axis.normalize();

    // 使用叉积计算 Y 轴（保证右手坐标系）
    Vec3 y_axis = (z_axis.cross(x_axis)).normalized();

    // 构造旋转矩阵 R = [x_axis | y_axis | z_axis]
    Mat33 R;
    R.col(0) = x_axis;
    R.col(1) = y_axis;
    R.col(2) = z_axis;

    // 转换为 SO3
    return SO3(R);
}

BoundingBox3D PoseEstimator::estimatePoseFromDetection(const Frame& frame,
                                                      const Detection& detection,
                                                      const Camera& camera) {

    // 步骤 1: 提取检测框内的点云
    PointCloud cloud = extractPointCloudFromDetection(frame, detection, camera);

    if (cloud.empty()) {
        LOG(WARNING) << "No valid points in detection box";
        return {Vec3::Zero(), Vec3::Zero(), SO3(), detection.confidence, detection.class_id};
    }

    // ========== 新增优化：体素下采样 ==========
    const float voxel_size = 0.005f;  // 5mm
    if (cloud.size() > 500) {
        cloud = cloud.voxelDownsample(voxel_size);
    }

    // ========== 新增优化：点数上限保护 ==========
    const size_t MAX_POINTS_FOR_OUTLIER_REMOVAL = 1000;
    if (cloud.size() > MAX_POINTS_FOR_OUTLIER_REMOVAL) {
        LOG(WARNING) << "Too many points (" << cloud.size() 
                     << "), skipping radius outlier removal to avoid freeze";
        // 直接使用下采样后的点云进行位姿估计
        return estimatePoseFromPointCloud(cloud, detection);
    }

    // 步骤 2: 去除离群点（仅当点数在合理范围内）
    PointCloud filtered = cloud.removeOutliersRadius(outlier_radius_, outlier_min_neighbors_);
    //PointCloud filtered = cloud;

    //PointCloud filtered = cloud.removeOutliers(20, 2.0f);   // K=20, 标准差倍数=2.0

    if (filtered.empty()) {
        LOG(WARNING) << "All points removed after outlier filtering, using original cloud";
        filtered = cloud;  // 回退到原始点云
    }

    // 计算权重（基于 ray_point）
    std::vector<float> weights;
    if (!frame.xyz_image_.empty()) {
        int cx = (detection.x_min + detection.x_max) / 2;
        int cy = (detection.y_min + detection.y_max) / 2;
        if (cx >= 0 && cx < frame.xyz_image_.cols && cy >= 0 && cy < frame.xyz_image_.rows) {
            cv::Vec3f pt_cv = frame.xyz_image_.at<cv::Vec3f>(cy, cx);
            if (!std::isnan(pt_cv[0]) && !std::isnan(pt_cv[1]) && !std::isnan(pt_cv[2])) {
                Vec3 ray_point(pt_cv[0], pt_cv[1], pt_cv[2]);
                const auto& points = filtered.getPoints();
                weights.resize(points.size());
                float sigma = 0.1f;  // 可根据海参尺寸调整，例如 0.08~0.12
                float sigma2 = sigma * sigma;
                for (size_t i = 0; i < points.size(); ++i) {
                    float dist = (points[i] - ray_point).norm();
                    weights[i] = std::exp(-dist * dist / (2.0f * sigma2));
                }
            }
        }
    }

    // 调用位姿估计
    BoundingBox3D bbox_3d;
    if (!weights.empty()) {
        bbox_3d = estimatePoseFromPointCloud(filtered, detection, &weights);
    } else {
        bbox_3d = estimatePoseFromPointCloud(filtered, detection);
    }
    
    // ========== 新增：重心与检测框中心射线点融合 ==========
    if (!frame.xyz_image_.empty()) {
        // 计算检测框中心像素坐标
        int cx = (detection.x_min + detection.x_max) / 2;
        int cy = (detection.y_min + detection.y_max) / 2;
        
        // 边界检查
        if (cx >= 0 && cx < frame.xyz_image_.cols && cy >= 0 && cy < frame.xyz_image_.rows) {
            cv::Vec3f pt_cv = frame.xyz_image_.at<cv::Vec3f>(cy, cx);
            if (!std::isnan(pt_cv[0]) && !std::isnan(pt_cv[1]) && !std::isnan(pt_cv[2])) {
                Vec3 ray_point(pt_cv[0], pt_cv[1], pt_cv[2]);
                
                // 可选：对射线点深度做范围检查
                if (ray_point(2) >= depth_filter_min_ && ray_point(2) <= depth_filter_max_) {
                    // 加权平均：ray_weight * ray_point + (1 - ray_weight) * centroid
                    float centroid_weight = 1.0f - fusion_ray_weight_;
                    bbox_3d.center = fusion_ray_weight_ * ray_point + centroid_weight * bbox_3d.center;
                }
            }
        }
    }
    
    return bbox_3d;
}

BoundingBox3D PoseEstimator::estimatePoseFromPointCloud(const PointCloud& cloud,
                                                       const Detection& detection,
                                                       const std::vector<float>* weights) const {
    BoundingBox3D bbox_3d;
    bbox_3d.confidence = detection.confidence;
    bbox_3d.class_id = detection.class_id;

    if (cloud.empty()) {
        LOG(ERROR) << "Cannot estimate pose from empty point cloud";
        return bbox_3d;
    }

    // 位置：加权或普通重心
    if (weights && weights->size() == cloud.size()) {
        bbox_3d.center = cloud.getWeightedCentroid(*weights);
    } else {
        bbox_3d.center = cloud.getCentroid();
    }

    // 主轴：加权或普通 PCA
    Vec3 principal_axis;
    if (weights && weights->size() == cloud.size()) {
        principal_axis = cloud.getWeightedPrincipalAxis(*weights);
    } else {
        principal_axis = cloud.getPrincipalAxis();
    }

    bbox_3d.rotation = computeRotation(principal_axis);
    auto dims = cloud.getDimensions();
    bbox_3d.dimensions = Vec3(dims[0], dims[1], dims[2]);

    return bbox_3d;
}

CoordinateAxes PoseEstimator::getCoordinateAxes(const SO3& rotation) {
    CoordinateAxes axes;
    Mat33 R = rotation.matrix();

    // 从旋转矩阵的列提取坐标轴
    axes.x_axis = R.col(0);
    axes.y_axis = R.col(1);
    axes.z_axis = R.col(2);

    return axes;
}

}  // namespace sea_cucumber_detect
