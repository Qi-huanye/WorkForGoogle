#include "sea_cucumber_detect/frame.h"

namespace sea_cucumber_detect {

namespace {

inline cv::Vec3f makeNaNPoint() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    return cv::Vec3f(nan, nan, nan);
}

}  // namespace

// ============ 构造函数 ============

Frame::Frame() {}

Frame::Frame(long id, uint64_t timestamp_us,
             const Mat& rgb_img, const Mat& depth_img)
    : id_(id), timestamp_us(timestamp_us),
      rgb_img_(rgb_img), depth_img_(depth_img) {}

// ============ 静态工厂方法 ============

Frame::FramePtr Frame::CreateFrame() {
    static unsigned long factory_id = 0;
    return std::make_shared<Frame>();
}

Frame::FramePtr Frame::CreateFrame(long id,
                                  uint64_t timestamp_us,
                                  const cv::Mat& rgb_img,
                                  const cv::Mat& depth_img,
                                  const Camera& camera,
                                  bool is_aligned) {
    auto frame = std::make_shared<Frame>(id, timestamp_us, rgb_img, depth_img);
    frame->is_rgb_depth_aligned_ = is_aligned;
    frame->frame_sequence_number_ = id;
    // 自动计算点云
    frame->computePointCloud(camera);
    return frame;
}

Frame::FramePtr Frame::CreateFrame(long id,
                                   uint64_t timestamp_us,
                                   const cv::Mat& rgb_img,
                                   const cv::Mat& depth_img,
                                   const rs2::depth_frame& depth_frame,
                                   const Camera& camera,
                                   bool is_aligned) {
    auto frame = std::make_shared<Frame>(id, timestamp_us, rgb_img, depth_img);
    frame->is_rgb_depth_aligned_ = is_aligned;
    frame->frame_sequence_number_ = id;
    frame->depth_timestamp_us_ = static_cast<uint64_t>(depth_frame.get_timestamp() * 1000.0);
    frame->computePointCloud(depth_frame, camera);
    return frame;
}

Frame::FramePtr Frame::CreateFrame(long id,
                                  uint64_t timestamp_us,
                                  const cv::Mat& rgb_img,
                                  const cv::Mat& depth_img,
                                  const sl::Mat& zed_xyz,
                                  const Camera& camera,
                                  bool is_aligned) {
    auto frame = std::make_shared<Frame>(id, timestamp_us, rgb_img, depth_img);
    frame->is_rgb_depth_aligned_ = is_aligned;
    frame->frame_sequence_number_ = id;

    // ZED point clouds may be retrieved into GPU memory. Copy back before
    // filling the CPU cv::Mat used by the existing pose-estimation path.
    auto& zed_xyz_host = const_cast<sl::Mat&>(zed_xyz);
    if (zed_xyz_host.updateCPUfromGPU() != sl::ERROR_CODE::SUCCESS) {
        LOG(ERROR) << "Failed to copy ZED XYZ point cloud from GPU to CPU";
        frame->xyz_image_.release();
        frame->pointcloud_computed_ = false;
        return frame;
    }

    int height = zed_xyz.getHeight();
    int width = zed_xyz.getWidth();
    frame->xyz_image_ = cv::Mat(height, width, CV_32FC3);

    // ZED MEASURE::XYZ/XYZRGBA point clouds are stored as F32_C4; the fourth
    // channel is ignored here because downstream code consumes only XYZ.
    auto* zed_xyz_ptr = zed_xyz_host.getPtr<sl::float4>(sl::MEM::CPU);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int idx = y * width + x;
            sl::float4 point = zed_xyz_ptr[idx];
            float x_cam = point.x;
            float y_cam = point.y;
            float z_cam = point.z;

            if (std::isfinite(x_cam) && std::isfinite(y_cam) && std::isfinite(z_cam) &&
                camera.isDepthValidPixel(x, y, z_cam)) {
                frame->xyz_image_.at<cv::Vec3f>(y, x) = cv::Vec3f(x_cam, y_cam, z_cam);
            } else {
                frame->xyz_image_.at<cv::Vec3f>(y, x) = makeNaNPoint();
            }
        }
    }
    frame->pointcloud_computed_ = true;
    return frame;
}

// ============ 点云处理（核心方法） ============

bool Frame::computePointCloud(const Camera& camera) {
    // 检查输入数据
    if (depth_img_.empty()) {
        LOG(ERROR) << "Depth image is empty!";
        return false;
    }

    int height = depth_img_.rows;
    int width = depth_img_.cols;

    // 创建点云图像 (H×W, 每像素3个float = XYZ)
    xyz_image_ = cv::Mat(height, width, CV_32FC3);

    // 获取相机内参
    const IntrinsicParams& depth_intrinsics = camera.getDepthIntrinsics();
    float fx = depth_intrinsics.fx;
    float fy = depth_intrinsics.fy;
    float cx = depth_intrinsics.cx;
    float cy = depth_intrinsics.cy;
    float depth_scale = camera.depth_scale_;

    // 遍历每个像素
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            // 获取原始深度值（通常是uint16_t，单位毫米）
            uint16_t raw_depth = depth_img_.at<uint16_t>(y, x);

            // 转换为米
            float depth_m = raw_depth * depth_scale;

            // 检查深度有效性
            if (!camera.isDepthValidPixel(x, y, depth_m)) {
                // 设置为NaN表示无效点
                xyz_image_.at<cv::Vec3f>(y, x) = makeNaNPoint();
                continue;
            }

            // 反投影公式：从像素坐标 + 深度 -> 相机坐标
            // X = (x - cx) * depth / fx
            // Y = (y - cy) * depth / fy
            // Z = depth
            float x_cam = (x - cx) * depth_m / fx;
            float y_cam = (y - cy) * depth_m / fy;
            float z_cam = depth_m;

            // 存储3D点
            xyz_image_.at<cv::Vec3f>(y, x) = cv::Vec3f(x_cam, y_cam, z_cam);
        }
    }

    pointcloud_computed_ = true;
    return true;
}

bool Frame::computePointCloud(const rs2::depth_frame& depth_frame, const Camera& camera) {
    if (!depth_frame) {
        LOG(ERROR) << "RealSense depth frame is invalid!";
        return false;
    }

    const int width = depth_frame.get_width();
    const int height = depth_frame.get_height();

    if (width <= 0 || height <= 0) {
        LOG(ERROR) << "Invalid RealSense depth frame size: " << width << "x" << height;
        return false;
    }

    if (!depth_img_.empty() && (depth_img_.cols != width || depth_img_.rows != height)) {
        LOG(WARNING) << "Depth image size and RealSense frame size mismatch: cv::Mat="
                     << depth_img_.cols << "x" << depth_img_.rows
                     << ", rs2=" << width << "x" << height;
    }

    xyz_image_ = cv::Mat(height, width, CV_32FC3);

    rs2::pointcloud pc;
    rs2::points points = pc.calculate(depth_frame);
    const rs2::vertex* vertices = points.get_vertices();

    if (vertices == nullptr) {
        LOG(ERROR) << "Failed to access RealSense point cloud vertices";
        xyz_image_.release();
        pointcloud_computed_ = false;
        return false;
    }

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const int idx = y * width + x;
            const rs2::vertex& v = vertices[idx];

            if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z) ||
                !camera.isDepthValidPixel(x, y, v.z)) {
                xyz_image_.at<cv::Vec3f>(y, x) = makeNaNPoint();
                continue;
            }

            xyz_image_.at<cv::Vec3f>(y, x) = cv::Vec3f(v.x, v.y, v.z);
        }
    }

    pointcloud_computed_ = true;
    return true;
}

bool Frame::getPoint3D(int x, int y, Vec3& point_out) const {
    if (xyz_image_.empty()) {
        LOG(ERROR) << "Point cloud not computed yet!";
        return false;
    }

    if (x < 0 || x >= xyz_image_.cols || y < 0 || y >= xyz_image_.rows) {
        LOG(ERROR) << "Pixel coordinate out of range: (" << x << ", " << y << ")";
        return false;
    }

    cv::Vec3f pt = xyz_image_.at<cv::Vec3f>(y, x);

    // 检查是否为有效点（非NaN）
    if (std::isnan(pt[0]) || std::isnan(pt[1]) || std::isnan(pt[2])) {
        return false;
    }

    point_out = Vec3(pt[0], pt[1], pt[2]);
    return true;
}

std::vector<Vec3> Frame::getPointCloud() const {
    std::vector<Vec3> cloud;

    if (xyz_image_.empty()) {
        LOG(ERROR) << "Point cloud not computed yet!";
        return cloud;
    }

    for (int y = 0; y < xyz_image_.rows; ++y) {
        for (int x = 0; x < xyz_image_.cols; ++x) {
            cv::Vec3f pt = xyz_image_.at<cv::Vec3f>(y, x);

            // 跳过NaN点
            if (std::isnan(pt[0]) || std::isnan(pt[1]) || std::isnan(pt[2])) {
                continue;
            }

            cloud.push_back(Vec3(pt[0], pt[1], pt[2]));
        }
    }

    return cloud;
}

std::vector<cv::Point3f> Frame::getPointCloudCV() const {
    std::vector<cv::Point3f> cloud;

    if (xyz_image_.empty()) {
        LOG(ERROR) << "Point cloud not computed yet!";
        return cloud;
    }

    for (int y = 0; y < xyz_image_.rows; ++y) {
        for (int x = 0; x < xyz_image_.cols; ++x) {
            cv::Vec3f pt = xyz_image_.at<cv::Vec3f>(y, x);

            // 跳过NaN点
            if (std::isnan(pt[0]) || std::isnan(pt[1]) || std::isnan(pt[2])) {
                continue;
            }

            cloud.push_back(cv::Point3f(pt[0], pt[1], pt[2]));
        }
    }

    return cloud;
}

void Frame::clearPointCloudCache() {
    xyz_image_.release();
    pointcloud_computed_ = false;
}

// ============ 深度图操作 ============

bool Frame::isDepthValid(int x, int y) const {
    if (depth_img_.empty() || x < 0 || x >= depth_img_.cols || y < 0 || y >= depth_img_.rows) {
        return false;
    }

    uint16_t raw_depth = depth_img_.at<uint16_t>(y, x);
    return raw_depth > 0;  // 0表示无效深度
}

float Frame::getDepth(int x, int y, const Camera& camera) const {
    if (!isDepthValid(x, y)) {
        return -1.0f;
    }

    uint16_t raw_depth = depth_img_.at<uint16_t>(y, x);
    return raw_depth * camera.depth_scale_;
}

void Frame::setDepth(int x, int y, float depth_value, const Camera& camera) {
    if (depth_img_.empty() || x < 0 || x >= depth_img_.cols || y < 0 || y >= depth_img_.rows) {
        LOG(ERROR) << "Invalid pixel coordinate or empty depth image";
        return;
    }

    // 从米转换回原始格式（通常是毫米的uint16_t）
    uint16_t raw_depth = static_cast<uint16_t>(depth_value / camera.depth_scale_);
    depth_img_.at<uint16_t>(y, x) = raw_depth;
}

// ============ 数据验证与管理 ============

bool Frame::validate() const {
    // 检查基本数据
    if (id_ < 0) {
        LOG(ERROR) << "Invalid frame ID: " << id_;
        return false;
    }

    if (rgb_img_.empty()) {
        LOG(ERROR) << "RGB image is empty";
        return false;
    }

    if (depth_img_.empty()) {
        LOG(ERROR) << "Depth image is empty";
        return false;
    }

    // 检查图像尺寸是否一致（RGB-D应该同尺寸或兼容）
    if (rgb_img_.rows != depth_img_.rows || rgb_img_.cols != depth_img_.cols) {
        LOG(WARNING) << "RGB and Depth image sizes mismatch: "
                    << rgb_img_.rows << "x" << rgb_img_.cols << " vs "
                    << depth_img_.rows << "x" << depth_img_.cols;
    }

    return true;
}

size_t Frame::getMemorySize() const {
    size_t total = 0;

    // RGB图像大小
    if (!rgb_img_.empty()) {
        total += rgb_img_.total() * rgb_img_.elemSize();
    }

    // 深度图大小
    if (!depth_img_.empty()) {
        total += depth_img_.total() * depth_img_.elemSize();
    }

    // 点云大小
    if (!xyz_image_.empty()) {
        total += xyz_image_.total() * xyz_image_.elemSize();
    }

    // 检测结果（近似）
    total += detections_.size() * sizeof(Detection);

    return total;
}

void Frame::clearCache() {
    clearPointCloudCache();
    detections_.clear();
}

void Frame::clearAll() {
    rgb_img_.release();
    depth_img_.release();
    xyz_image_.release();
    detections_.clear();
    pointcloud_computed_ = false;
}

}  // namespace sea_cucumber_detect
