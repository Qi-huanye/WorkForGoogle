#pragma once
#ifndef DETECT_CAMERA_H
#define DETECT_CAMERA_H

#include "sea_cucumber_detect/common_include.h"
#include "sea_cucumber_detect/type.h"

namespace sea_cucumber_detect {

/**
 * @class Camera
 * @brief RGB-D 相机模型和坐标变换
 * 管理RGB相机、深度相机的内外参，提供世界坐标系、相机坐标系、像素坐标系之间的变换
 */
class Camera {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    typedef std::shared_ptr<Camera> CameraPtr;  ///< 智能指针类型

    Camera();

    /**
     * @brief 从 IntrinsicParams 构造（推荐）
     *
     * @param rgb_intrinsics RGB相机内参
     * @param depth_intrinsics 深度相机内参
     * @param T_rgb_to_depth RGB到深度的相对变换（默认单位变换）
     * @param depth_scale 深度缩放因子（默认0.001）
     */
    Camera(const IntrinsicParams& rgb_intrinsics,
           const IntrinsicParams& depth_intrinsics,
           const SE3& T_rgb_to_depth = SE3(),
           float depth_scale = 0.001f);

    // ============ 旧版本兼容的成员变量 ============
    // double fx_ = 0, fy_ = 0, cx_ = 0, cy_ = 0, baseline_ = 0;           ///< RGB相机参数
    // double fx_depth_ = 0, fy_depth_ = 0, cx_depth_ = 0, cy_depth_ = 0, baseline_depth_ = 0;  ///< 深度相机参数
    // std::vector<double> dist_coeffs_ = {0};                             ///< 畸变参数
    SE3 pose_;                                                          ///< 外参
    SE3 pose_inv_;                                                      ///< 外参的逆
    double depth_scale_ = 0.001;                                        ///< 毫米转米缩放因子

    // ============ RGB-D 新版本内参管理 ============
    IntrinsicParams rgb_intrinsics_;                                    ///< RGB相机内参
    IntrinsicParams depth_intrinsics_;                                  ///< 深度相机内参
    SE3 T_rgb_to_depth_;                                                ///< RGB到深度相机的相对变换

    // ============ 深度范围和有效性检查 ============
    float min_depth_ = 0.3f;                                            ///< 最小有效深度（米）
    float max_depth_ = 8.0f;                                            ///< 最大有效深度（米）

    /**
     * @brief 设置深度有效范围
     *
     * @param min_depth 最小深度（米）
     * @param max_depth 最大深度（米）
     */
    void setDepthRange(float min_depth, float max_depth) {
        min_depth_ = min_depth;
        max_depth_ = max_depth;
    }

    void setRGBToDepthTransform(const SE3& T_rgb_to_depth) {
        T_rgb_to_depth_ = T_rgb_to_depth;
    }

    /**
     * @brief 检查像素处深度值是否有效（新版本）
     *
     * @param x 像素x坐标
     * @param y 像素y坐标
     * @param depth_value 深度值（米）
     * @return bool 是否有效
     */
    bool isDepthValidPixel(int x, int y, float depth_value) const;

    /**
     * @brief 深度值滤波（去除极值、噪声）
     *
     * @param raw_depth 原始深度值（米）
     * @return float 滤波后的深度值，若无效则返回-1
     */
    float filterDepth(float raw_depth) const;

    /**
     * @brief 转换深度值：从原始值到实际距离（米）
     *
     * @param raw_depth 原始深度值（通常是16位整数）
     * @return double 距离（米）
     */
    inline double depth_to_meters(uint16_t raw_depth) const {
        return raw_depth * depth_scale_;
    }

    // ============ 获取相机参数 ============

    Vec3 camera2world(const Vec3 &p_c, const SE3 &T_c_w);

    /**
     * @brief 获取RGB相机外参
     *
     * @return SE3 世界到RGB相机的变换
     */
    SE3 pose() const { return pose_; }

    /**
     * @brief 获取RGB相机外参的逆
     *
     * @return SE3 RGB相机到世界的变换
     */
    SE3 pose_inv() const { return pose_inv_; }

    /**
     * @brief 获取RGB相机内参矩阵（新版本）
     *
     * @return Mat33 RGB相机内参矩阵 K
     */
    Mat33 getRGBIntrinsicMatrix() const {
        return rgb_intrinsics_.getK();
    }

    /**
     * @brief 获取深度相机内参矩阵（新版本）
     *
     * @return Mat33 深度相机内参矩阵
     */
    Mat33 getDepthIntrinsicMatrix() const {
        return depth_intrinsics_.getK();
    }

    /**
     * @brief 获取RGB相机内参结构体
     *
     * @return const IntrinsicParams& RGB内参
     */
    const IntrinsicParams& getRGBIntrinsics() const {
        return rgb_intrinsics_;
    }

    /**
     * @brief 获取深度相机内参结构体
     *
     * @return const IntrinsicParams& 深度内参
     */
    const IntrinsicParams& getDepthIntrinsics() const {
        return depth_intrinsics_;
    }

    /**
     * @brief 检查相机是否已标定
     *
     * @return bool 所有内参是否有效
     */
    bool isCalibrated() const;

    // ============ 坐标变换函数 ============

    /**
     * @brief RGB像素 + 深度像素值 → 世界坐标（RGB-D相机专用）
     *
     * @param rgb_pixel RGB图像中的像素坐标
     * @param depth_pixel 深度图像中的像素坐标
     * @param depth_value 深度值（米）
     * @param T_c_w 世界到相机的变换
     * @return Vec3 世界坐标系下的3D点
     */
    Vec3 depthPixelToWorldPoint(const Vec2& rgb_pixel,
                               const Vec2& depth_pixel,
                               float depth_value,
                               const SE3& T_c_w);

    /**
     * @brief 从RealSense标定文件初始化相机参数（预留接口）
     *
     * @param calibration_file 标定文件路径
     * @return bool 是否初始化成功
     */
    bool initFromRealSense(const std::string& calibration_file);

};  // class Camera

}  // namespace sea_cucumber_detect

#endif  // DETECT_CAMERA_H
