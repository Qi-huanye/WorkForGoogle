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

// ============ 获取相机参数 ============

bool Camera::isCalibrated() const {
    return rgb_intrinsics_.isValid() && depth_intrinsics_.isValid();
}

// ============ 坐标变换函数 ============
Vec3 Camera::camera2world(const Vec3 &p_c, const SE3 &T_c_w){
    return T_c_w.inverse() * pose_inv_ * p_c;
};

}  // namespace sea_cucumber_detect