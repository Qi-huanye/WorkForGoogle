#pragma once
#ifndef DETECT_TYPES_H
#define DETECT_TYPES_H

#include "sea_cucumber_detect/common_include.h"
#include "sea_cucumber_detect/nanoflann.hpp"

namespace sea_cucumber_detect {

    /**
     * @struct Detection
     * @brief 目标检测结果（YOLO11 输出）
     *
     * 存储YOLO11模型输出的目标检测框和置信度信息
     * 与 detector.h 中的 TensorRT 推理结果和 NMS 后处理兼容
     */
    struct Detection {
        int x_min;              ///< 左上角 x 坐标 (像素)
        int y_min;              ///< 左上角 y 坐标 (像素)
        int x_max;              ///< 右下角 x 坐标 (像素)
        int y_max;              ///< 右下角 y 坐标 (像素)
        float confidence;       ///< 置信度 [0, 1]
        int class_id;           ///< 类别 ID (海参检测中: 0=海参, 其他预留)

        /**
         * @brief 获取检测框宽度
         */
        int width() const { return x_max - x_min; }

        /**
         * @brief 获取检测框高度
         */
        int height() const { return y_max - y_min; }

        /**
         * @brief 获取检测框面积
         */
        int area() const { return width() * height(); }

        /**
         * @brief 获取检测框中心点
         */
        cv::Point center() const {
            return cv::Point((x_min + x_max) / 2, (y_min + y_max) / 2);
        }

        /**
         * @brief 检查点是否在检测框内
         */
        bool contains(int x, int y) const {
            return x >= x_min && x <= x_max && y >= y_min && y <= y_max;
        }

        /**
         * @brief 检测框转换为 OpenCV Rect
         */
        cv::Rect toRect() const {
            return cv::Rect(x_min, y_min, width(), height());
        }

        /**
         * @brief 使用中心和宽高创建 Detection
         */
        static Detection fromCenterWH(int cx, int cy, int w, int h,
                                     float conf, int cls_id) {
            return {cx - w/2, cy - h/2, cx + w/2, cy + h/2, conf, cls_id};
        }
    };


    /**
     * @struct IntrinsicParams
     * @brief 相机内参结构体
     *
     * 统一管理RGB或Depth相机的内参、分辨率和畸变系数
     * 用于坐标变换和点云生成
     */
    struct IntrinsicParams {
        double fx = 0;                          ///< x 方向焦距 (像素)
        double fy = 0;                          ///< y 方向焦距 (像素)
        double cx = 0;                          ///< 主点 x 坐标 (像素)
        double cy = 0;                          ///< 主点 y 坐标 (像素)
        int width = 0;                          ///< 图像宽度 (像素)
        int height = 0;                         ///< 图像高度 (像素)
        std::vector<double> distortion_coeffs;  ///< 畸变系数 [k1, k2, p1, p2, k3]
    
        /**
         * @brief 获取相机内参矩阵 K
         *
         * @return Mat33 相机内参矩阵
         */
        Mat33 getK() const {
            Mat33 K;
            K << fx, 0, cx,
                 0, fy, cy,
                 0, 0, 1;
            return K;
        }

        /**
         * @brief 获取相机内参矩阵的逆（用于反投影）
         *
         * @return Mat33 相机内参矩阵的逆
         */
        Mat33 getKInv() const {
            Mat33 K_inv;
            K_inv << 1.0/fx, 0, -cx/fx,
                     0, 1.0/fy, -cy/fy,
                     0, 0, 1;
            return K_inv;
        }

        /**
         * @brief 检查内参是否有效
         *
         * @return bool 内参是否全部非零且为正
         */
        bool isValid() const {
            return fx > 0 && fy > 0 && cx > 0 && cy > 0 && width > 0 && height > 0;
        }

        /**
         * @brief 验证图像坐标是否在范围内
         *
         * @param x 像素 x 坐标
         * @param y 像素 y 坐标
         * @return bool 坐标是否有效
         */
        bool isPixelInRange(int x, int y) const {
            return x >= 0 && x < width && y >= 0 && y < height;
        }

    };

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

    /**
     * @struct BoundingBox3D
     * @brief 3D 检测框和海参位姿
     *
     * 存储海参的 3D 位置、朝向和尺寸
     */
    struct BoundingBox3D {
        Vec3 center;              ///< 海参中心位置（相机坐标或世界坐标）
        Vec3 dimensions;          ///< 物体尺寸：[length, width, height]（米）
        SO3 rotation;             ///< 旋转矩阵（海参主轴方向作为 Z 轴）
        float confidence;         ///< 检测置信度 [0, 1]
        int class_id;             ///< 类别 ID

        /**
         * @brief 获取完整的 6D 位姿（SE3）
         *
         * @return SE3 包含旋转和平移的变换矩阵
         */
        SE3 getPose() const {
            return SE3(rotation, center);
        }
    };

    /**
     * @struct CoordinateAxes
     * @brief 坐标轴向量
     */
    struct CoordinateAxes {
        Vec3 x_axis;  ///< X轴方向
        Vec3 y_axis;  ///< Y轴方向
        Vec3 z_axis;  ///< Z轴方向
    };

    /**
     * @struct CucumberDetectionResult
     * @brief 海参检测和位姿估计的完整结果
     *
     * 包含单个海参的位置、姿态和置信度
     * 用于传递给机械臂控制系统
     */
    struct CucumberDetectionResult {
        bool valid = false;                  ///< 结果是否有效
        Vec3 position;                       ///< 海参中心位置（米，相机坐标系）
        Eigen::Quaterniond quaternion;       ///< 海参姿态四元数 (w, x, y, z)
        double confidence = 0.0;             ///< 检测置信度 [0, 1]
        uint64_t timestamp_us = 0;           ///< 时间戳（微秒）

        // ============ 坐标系信息（用于可视化）============
        Vec3 x_axis = Vec3::Zero();          ///< X轴方向（相机坐标系）
        Vec3 y_axis = Vec3::Zero();          ///< Y轴方向（相机坐标系）
        Vec3 z_axis = Vec3::Zero();          ///< Z轴方向（相机坐标系）

    };

    struct DisplayFrame {
        cv::Mat rgb;
        std::vector<CucumberDetectionResult> results;
        std::vector<Detection> detections;
    };

} // namespace sea_cucumber_detect

#endif // DETECT_TYPES_H
