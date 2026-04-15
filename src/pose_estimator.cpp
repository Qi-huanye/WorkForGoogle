#include "sea_cucumber_detect/pose_estimator.h"

namespace sea_cucumber_detect {

BoundingBox3D PoseEstimator::estimatePoseFromDetection(const Frame& frame,
                                                      const Detection& detection,
                                                      const Camera& camera) {

    // 步骤 1: 提取检测框内的点云
    PointCloud cloud = extractPointCloudFromDetection(frame, detection, camera);

    if (cloud.empty()) {
        LOG(WARNING) << "No valid points in detection box";
        return {Vec3::Zero(), Vec3::Zero(), SO3(), detection.confidence, detection.class_id};
    }

    // 检查点云数量是否满足最小要求
    if (cloud.size() < min_points_for_pose_estimation_) {
        LOG(WARNING) << "Too few points for pose estimation: " << cloud.size()
                     << " < " << min_points_for_pose_estimation_;
        return {Vec3::Zero(), Vec3::Zero(), SO3(), detection.confidence, detection.class_id};
    }

    // ========== 优化：体素下采样 ==========
    if (cloud.size() > 500) {
        cloud = cloud.voxelDownsample(voxel_size_);
    }

    // 步骤 2: 去除离群点（仅当点数在合理范围内
    PointCloud filtered;
    //点数上限保护
    const size_t MAX_POINTS_FOR_OUTLIER_REMOVAL = 1000;
    if (cloud.size() > MAX_POINTS_FOR_OUTLIER_REMOVAL) {
        LOG(WARNING) << "Too many points (" << cloud.size() 
                     << "), skipping radius outlier removal to avoid freeze";
        // 直接使用下采样后的点云进行位姿估计
        filtered = cloud;
    }
    else{
        //filtered = cloud.removeOutliersRadius(outlier_radius_, outlier_min_neighbors_);
        filtered = cloud;
        //filtered = cloud.removeOutliers(20, 2.0f);   // K=20, 标准差倍数=2.0
    }

    if (filtered.empty()) {
        LOG(WARNING) << "All points removed after outlier filtering, using original cloud";
        filtered = cloud;  // 回退到原始点云
    }

    // 步骤 3:计算权重（基于 ray_point）
    std::vector<float> weights;
    if (!frame.depth_img_.empty()) {
        int cx = (detection.x_min + detection.x_max) / 2;
        int cy = (detection.y_min + detection.y_max) / 2;
        float robust_depth = camera.getRobustDepth(frame.depth_img_, cx, cy, 5);
        if (robust_depth > 0) {
            // *** 关键修复：使用 RGB 内参，因为 detection 框是基于 RGB 图像的 ***
            const IntrinsicParams& rgb_intr = camera.getRGBIntrinsics();
            float x_cam = (cx - rgb_intr.cx) * robust_depth / rgb_intr.fx;
            float y_cam = (cy - rgb_intr.cy) * robust_depth / rgb_intr.fy;
            Vec3 ray_point(x_cam, y_cam, robust_depth);

            const auto& points = filtered.getPoints();
            weights.resize(points.size());
            float sigma = 0.15f;
            float sigma2 = sigma * sigma;
            for (size_t i = 0; i < points.size(); ++i) {
                float dist = (points[i] - ray_point).norm();
                weights[i] = std::exp(-dist * dist / (2.0f * sigma2));
            }
        }
    }

    // 步骤 4:调用位姿估计
    BoundingBox3D bbox_3d;
    if (!weights.empty()) {
        bbox_3d = estimatePoseFromPointCloud(filtered, detection, &weights);
    } else {
        bbox_3d = estimatePoseFromPointCloud(filtered, detection);
    }
    
    // ========== 新增：重心与检测框中心射线点融合 ==========
    if (!frame.depth_img_.empty()) {
        int cx = (detection.x_min + detection.x_max) / 2;
        int cy = (detection.y_min + detection.y_max) / 2;
        float robust_depth = camera.getRobustDepth(frame.depth_img_, cx, cy, 5);
        if (robust_depth > 0) {
            // *** 关键修复：使用 RGB 内参，因为 detection 框是基于 RGB 图像的 ***
            const IntrinsicParams& rgb_intr = camera.getRGBIntrinsics();
            float x_cam = (cx - rgb_intr.cx) * robust_depth / rgb_intr.fx;
            float y_cam = (cy - rgb_intr.cy) * robust_depth / rgb_intr.fy;
            Vec3 ray_point(x_cam, y_cam, robust_depth);

            if (robust_depth >= depth_filter_min_ && robust_depth <= depth_filter_max_) {
                float centroid_weight = 1.0f - fusion_ray_weight_;
                bbox_3d.center = fusion_ray_weight_ * ray_point + centroid_weight * bbox_3d.center;
            }
        }
    }
    
    return bbox_3d;
}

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
    std::vector<Vec3> principal_axes;
    if (weights && weights->size() == cloud.size()) {
        principal_axes = cloud.getWeightedPrincipalAxes(*weights);
    } else {
        principal_axes = cloud.getPrincipalAxes();
    }

    bbox_3d.rotation = computeRotation(principal_axes);
    auto dims = cloud.getDimensions();
    bbox_3d.dimensions = Vec3(dims[0], dims[1], dims[2]);

    return bbox_3d;
}

SO3 PoseEstimator::computeRotation(const std::vector<Vec3>& axes) const {
    if (axes.size() < 3) {
        LOG(ERROR) << "Need 3 principal axes";
        return SO3();
    }
    Vec3 z = axes[0].normalized();
    Vec3 ref = axes[1].normalized();

    // 若参考方向接近 Z 轴，选择最不平行的标准轴
    if (std::abs(z.dot(ref)) > 0.9999) {
        ref = Vec3::UnitX();
        if (std::abs(z.dot(ref)) > 0.9999) ref = Vec3::UnitY();
    }

    Vec3 x = (ref - z * z.dot(ref)).normalized();
    Vec3 y = z.cross(x).normalized();
    // 确保右手系：x = y.cross(z);  // 可选
    Mat33 R;
    R.col(0) = x;
    R.col(1) = y;
    R.col(2) = z;
    return SO3(R);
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
