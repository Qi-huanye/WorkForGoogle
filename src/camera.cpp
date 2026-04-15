#include "sea_cucumber_detect/camera.h"

namespace sea_cucumber_detect {

// ============ 构造函数 ============

Camera::Camera() {}

Camera::Camera(const IntrinsicParams& rgb_intrinsics,
               const IntrinsicParams& depth_intrinsics,
               const SE3& T_rgb_to_depth,
               float depth_scale)
    : rgb_intrinsics_(rgb_intrinsics),
      depth_intrinsics_(depth_intrinsics),
      T_rgb_to_depth_(T_rgb_to_depth),
      depth_scale_(depth_scale) {
    pose_ = SE3();  // 默认单位变换
    pose_inv_ = pose_.inverse();
}

// ============ 深度有效性检查 ============

bool Camera::isDepthValidPixel(int x, int y, float depth_value) const {
    // 检查像素坐标是否在有效范围内
    if (!depth_intrinsics_.isPixelInRange(x, y)) {
        return false;
    }
    // 检查深度值是否在有效范围内
    return depth_value >= min_depth_ && depth_value <= max_depth_;
}

// 在 camera2world 函数之后添加：

float Camera::getRobustDepth(const cv::Mat& depth_img, int x, int y, int window_size) const {
    if (depth_img.empty() || depth_img.type() != CV_16UC1) {
        return -1.0f;
    }

    // 1. 尝试直接读取
    if (x >= 0 && x < depth_img.cols && y >= 0 && y < depth_img.rows) {
        uint16_t raw = depth_img.at<uint16_t>(y, x);
        if (raw > 0) {
            float depth_m = raw * depth_scale_;
            if (isDepthValidPixel(x, y, depth_m))
                return depth_m;
        }
    }

    // 2. 窗口插值后备（取有效深度的中值）
    std::vector<float> valid_depths;
    int half = window_size / 2;
    for (int dy = -half; dy <= half; ++dy) {
        for (int dx = -half; dx <= half; ++dx) {
            int nx = x + dx;
            int ny = y + dy;
            if (nx < 0 || nx >= depth_img.cols || ny < 0 || ny >= depth_img.rows)
                continue;
            uint16_t raw = depth_img.at<uint16_t>(ny, nx);
            if (raw == 0) continue;
            float d = raw * depth_scale_;
            if (isDepthValidPixel(nx, ny, d))
                valid_depths.push_back(d);
        }
    }

    if (valid_depths.empty())
        return -1.0f;

    // 中值滤波，抗噪声能力强
    size_t n = valid_depths.size();
    std::nth_element(valid_depths.begin(), valid_depths.begin() + n/2, valid_depths.end());
    return valid_depths[n/2];
}

// ============ 获取相机参数 ============

bool Camera::isCalibrated() const {
    return rgb_intrinsics_.isValid() && depth_intrinsics_.isValid();
}

// ============ 坐标变换函数 ============
Vec3 Camera::camera2world(const Vec3 &p_c, const SE3 &T_c_w){
    return T_c_w.inverse() * pose_inv_ * p_c;
};

}  // namespace sea_cucumber_detect