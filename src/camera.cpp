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

float Camera::filterDepth(float raw_depth) const {
    // 检查深度是否在有效范围内
    if (raw_depth < min_depth_ || raw_depth > max_depth_) {
        return -1.0f;  // 返回无效标志
    }
    // 可以添加更复杂的滤波（如中值滤波）
    return raw_depth;
}

// ============ 获取相机参数 ============

bool Camera::isCalibrated() const {
    return rgb_intrinsics_.isValid() && depth_intrinsics_.isValid();
}

// ============ 坐标变换函数 ============

Vec3 Camera::depthPixelToWorldPoint(const Vec2& rgb_pixel,
                                   const Vec2& depth_pixel,
                                   float depth_value,
                                   const SE3& T_c_w) {
    // RGB-D 相机专用：从RGB像素 + Depth像素值 -> 3D世界坐标
    //
    // 步骤：
    // 1. 使用深度像素从深度图获取3D点（深度相机坐标）
    // 2. 如果RGB和Depth相机不同，需要变换到RGB相机坐标
    // 3. 再变换到世界坐标

    // 从深度像素坐标 + 深度值转换为深度相机坐标
    Vec3 p_depth_camera(
        (depth_pixel(0, 0) - depth_intrinsics_.cx) * depth_value / depth_intrinsics_.fx,
        (depth_pixel(1, 0) - depth_intrinsics_.cy) * depth_value / depth_intrinsics_.fy,
        depth_value
    );

    // 如果RGB和Depth相机存在相对变换，需要转换到RGB相机坐标
    Vec3 p_rgb_camera;
    if (T_rgb_to_depth_.rotationMatrix().trace() > 2.9) {
        // T_rgb_to_depth_ 几乎是单位变换，直接使用RGB像素
        p_rgb_camera = Vec3(
            (rgb_pixel(0, 0) - rgb_intrinsics_.cx) * depth_value / rgb_intrinsics_.fx,
            (rgb_pixel(1, 0) - rgb_intrinsics_.cy) * depth_value / rgb_intrinsics_.fy,
            depth_value
        );
    } else {
        // 需要从深度相机变换到RGB相机
        p_rgb_camera = T_rgb_to_depth_.inverse() * p_depth_camera;
    }

    // 最后从RGB相机坐标变换到世界坐标
    return camera2world(p_rgb_camera, T_c_w);
}

Vec3 Camera::camera2world(const Vec3 &p_c, const SE3 &T_c_w){
    return T_c_w.inverse() * pose_inv_ * p_c;
};

bool Camera::initFromRealSense(const std::string& calibration_file) {
    // TODO: 实现从RealSense标定文件读取内参的功能
    // 此方法为预留接口，用于未来与RealSense设备的集成
    LOG(WARNING) << "RealSense initialization not yet implemented";
    return false;
}

}  // namespace sea_cucumber_detect