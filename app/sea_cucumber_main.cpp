#include <iostream>
#include <iomanip>
#include <chrono>
#include <memory>
#include <thread>
#include <queue>
#include <mutex>
#include <atomic>
#include <librealsense2/rs.hpp>
#include <opencv2/opencv.hpp>
#include <glog/logging.h>

#include "sea_cucumber_detect/sea_cucumber.h"
#include "sea_cucumber_detect/camera.h"
#include "sea_cucumber_detect/config.h"
#include "sea_cucumber_detect/type.h"

using namespace sea_cucumber_detect;

// ============ 显示线程相关数据结构 ============

struct DisplayFrame {
    cv::Mat rgb;
    cv::Mat depth;
    std::vector<CucumberDetectionResult> results;
};

/**
 * @brief 显示线程工作函数
 * 处理所有UI相关操作（imshow、waitKey），避免阻塞检测线程
 */
void displayWorkerThread(std::queue<DisplayFrame>& display_queue,
                        std::mutex& queue_mutex,
                        std::atomic<bool>& running,
                        const Camera& camera) {
    LOG(INFO) << "Display thread started";

    while (running) {
        DisplayFrame frame_to_display;
        bool has_frame = false;

        {
            std::lock_guard<std::mutex> lock(queue_mutex);
            if (!display_queue.empty()) {
                frame_to_display = display_queue.front();
                display_queue.pop();
                has_frame = true;
            }
        }

        if (has_frame) {
            // 绘制坐标轴
            if (!frame_to_display.results.empty()) {
                SeaCucumberDetector::drawCoordinateAxes(frame_to_display.rgb,
                                                       frame_to_display.results,
                                                       camera,
                                                       0.08f);
            }

            // 显示图像
            cv::imshow("RGB Stream", frame_to_display.rgb);
            cv::imshow("Depth Stream", frame_to_display.depth);

            // 非阻塞式键盘输入检查
            char key = static_cast<char>(cv::waitKey(1));
            if (key == 27) {  // ESC键
                running = false;
                LOG(INFO) << "ESC pressed, stopping...";
            }
        } else {
            // 没有帧时短暂休眠，避免忙轮询
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    LOG(INFO) << "Display thread exited";
}

// ============ 从 RealSense 内参创建相机对象 ============
Camera create_camera_from_realsense(const rs2::pipeline_profile& profile) {
    // 获取 RGB 流信息
    auto color_stream = profile.get_stream(RS2_STREAM_COLOR);
    auto color_video = color_stream.as<rs2::video_stream_profile>();
    auto color_intrinsics = color_video.get_intrinsics();

    // 获取深度流信息
    auto depth_stream = profile.get_stream(RS2_STREAM_DEPTH);
    auto depth_video = depth_stream.as<rs2::video_stream_profile>();
    auto depth_intrinsics = depth_video.get_intrinsics();

    // 创建 RGB 内参结构体
    IntrinsicParams rgb_params;
    rgb_params.fx = color_intrinsics.fx;
    rgb_params.fy = color_intrinsics.fy;
    rgb_params.cx = color_intrinsics.ppx;
    rgb_params.cy = color_intrinsics.ppy;
    rgb_params.width = color_video.width();
    rgb_params.height = color_video.height();
    // 畸变系数（如果需要）
    for (int i = 0; i < 5; ++i) {
        rgb_params.distortion_coeffs.push_back(color_intrinsics.coeffs[i]);
    }

    // 创建深度内参结构体
    IntrinsicParams depth_params;
    depth_params.fx = depth_intrinsics.fx;
    depth_params.fy = depth_intrinsics.fy;
    depth_params.cx = depth_intrinsics.ppx;
    depth_params.cy = depth_intrinsics.ppy;
    depth_params.width = depth_video.width();
    depth_params.height = depth_video.height();
    for (int i = 0; i < 5; ++i) {
        depth_params.distortion_coeffs.push_back(depth_intrinsics.coeffs[i]);
    }

    // 获取 RGB 到深度的相对变换（RealSense 一般已对齐，为单位变换）
    SE3 T_rgb_to_depth;  // 默认单位变换

    // 创建并返回相机对象
    Camera camera(rgb_params, depth_params, T_rgb_to_depth, 0.001f);
    camera.setDepthRange(0.1f, 10.0f);  // 设置有效深度范围：0.1m - 10m

    LOG(INFO) << "Camera object created successfully";
    return camera;
}

// ============ 将深度帧转换为显示用的灰度图 ============
cv::Mat depth_frame_to_display(const rs2::depth_frame& depth_frame) {
    int w = depth_frame.get_width();
    int h = depth_frame.get_height();
    const uint16_t* depth_data = reinterpret_cast<const uint16_t*>(depth_frame.get_data());

    cv::Mat depth_mat(h, w, CV_16UC1, const_cast<uint16_t*>(depth_data));

    // 找到有效深度范围（排除0值）
    double min_val, max_val;
    cv::minMaxLoc(depth_mat, &min_val, &max_val, nullptr, nullptr, depth_mat != 0);

    // 归一化到 0-255 的 8 位灰度图像用于显示
    cv::Mat depth_gray;
    if (max_val > min_val) {
        depth_mat.convertTo(depth_gray, CV_8UC1, 255.0 / (max_val - min_val),
                           -min_val * 255.0 / (max_val - min_val));
    } else {
        depth_mat.convertTo(depth_gray, CV_8UC1);
    }

    return depth_gray;
}

// ============ 将检测结果绘制到图像上 ============
void draw_detection_on_image(cv::Mat& rgb_image,
                             const CucumberDetectionResult& result) {
    if (!result.valid) {
        cv::putText(rgb_image, "No Detection", cv::Point(20, 60),
                   cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2);
        return;
    }

    // 绘制检测信息
    std::string pos_text = cv::format("Pos: (%.2f, %.2f, %.2f) m",
                                      result.position(0), result.position(1), result.position(2));
    std::string quat_text = cv::format("Quat: (%.2f, %.2f, %.2f, %.2f)",
                                       result.quaternion.w(), result.quaternion.x(),
                                       result.quaternion.y(), result.quaternion.z());
    std::string conf_text = cv::format("Confidence: %.2f", result.confidence);

    cv::putText(rgb_image, pos_text, cv::Point(20, 60),
               cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 1);
    cv::putText(rgb_image, quat_text, cv::Point(20, 90),
               cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 1);
    cv::putText(rgb_image, conf_text, cv::Point(20, 120),
               cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 1);
}

// ============ 主函数 ============
int main(int argc, char* argv[]) {
    // 初始化日志系统
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = 1;
    FLAGS_minloglevel = 0;  // 0=INFO, 1=WARNING, 2=ERROR

    LOG(INFO) << "=== Sea Cucumber Detection System Started ===";

    try {
        // ========== 第零步：初始化配置文件 ==========
        LOG(INFO) << "Loading configuration...";
        std::string config_file = "../config/default.yaml";

        if (!Config::SetParameterFile(config_file)) {
            LOG(WARNING) << "Failed to load config file: " << config_file
                        << ". Using default values.";
        } else {
            LOG(INFO) << "Configuration loaded successfully";
        }

        // 从配置文件读取参数（带默认值）
        std::string engine_path = Config::Get<std::string>("engine_path");
        float conf_threshold = Config::Get<double>("conf_threshold");
        float nms_threshold = Config::Get<double>("nms_threshold");
        float outlier_radius = Config::Get<double>("outlier_radius") / 1000.0f;  // mm 转 m
        int min_neighbors = Config::Get<int>("min_neighbors");
        float min_depth = Config::Get<double>("min_depth");
        float max_depth = Config::Get<double>("max_depth");
        bool verbose = false;
        // ========== 第一步：初始化 RealSense 摄像头 ==========
        LOG(INFO) << "Initializing RealSense camera...";

        rs2::context ctx;
        auto device_list = ctx.query_devices();

        if (device_list.size() == 0) {
            throw std::runtime_error("No RealSense device found. Please check the connection.");
        }

        rs2::device dev = device_list.front();

        // 从配置文件读取摄像头参数
        int rgb_width = Config::Get<int>("rgb_width");
        int rgb_height = Config::Get<int>("rgb_height");
        int rgb_fps = Config::Get<int>("rgb_fps");
        int depth_width = Config::Get<int>("depth_width");
        int depth_height = Config::Get<int>("depth_height");
        int depth_fps = Config::Get<int>("depth_fps");


        // 配置数据流
        rs2::config cfg;
        cfg.enable_stream(RS2_STREAM_COLOR, rgb_width, rgb_height, RS2_FORMAT_RGB8, rgb_fps);
        cfg.enable_stream(RS2_STREAM_DEPTH, depth_width, depth_height, RS2_FORMAT_Z16, depth_fps);

        // 启动 pipeline
        rs2::pipeline pipe;
        rs2::pipeline_profile profile = pipe.start(cfg);

        // 打印摄像头内参
        auto color_stream = profile.get_stream(RS2_STREAM_COLOR);
        auto depth_stream = profile.get_stream(RS2_STREAM_DEPTH);

        LOG(INFO) << "RealSense camera initialized successfully";

        // ========== 第二步：创建相机对象 ==========
        LOG(INFO) << "Creating camera model...";
        Camera camera = create_camera_from_realsense(profile);

        if (!camera.isCalibrated()) {
            throw std::runtime_error("Camera calibration failed");
        }
        LOG(INFO) << "Camera model created and validated";

        // ========== 第三步：初始化海参检测器 ==========
        LOG(INFO) << "Initializing SeaCucumberDetector...";

        // 使用配置文件中的引擎路径
        SeaCucumberDetector detector;
        if (!detector.initialize(engine_path, camera)) {
            throw std::runtime_error("Failed to initialize SeaCucumberDetector");
        }

        // 配置检测参数（从配置文件读取）
        detector.setDetectionParams(conf_threshold, nms_threshold);
        detector.setPointCloudParams(outlier_radius, min_neighbors);
        detector.setDepthRange(min_depth, max_depth);
        detector.setVerbose(verbose);

        LOG(INFO) << "SeaCucumberDetector initialized successfully";

        // ========== 第四步：创建显示窗口 ==========
        cv::namedWindow("RGB Stream", cv::WINDOW_AUTOSIZE);
        cv::namedWindow("Depth Stream", cv::WINDOW_AUTOSIZE);

        LOG(INFO) << "Starting main loop. Press ESC to exit.";
        std::cout << "\n=== 实时显示已启动 ===" << std::endl;
        std::cout << "按 ESC 退出程序" << std::endl << std::endl;

        // ========== 第五步：启动显示线程和主处理循环 ==========

        // 创建线程安全的显示队列
        std::queue<DisplayFrame> display_queue;
        std::mutex queue_mutex;
        std::atomic<bool> display_running(true);

        // 启动显示线程
        std::thread display_thread(displayWorkerThread, std::ref(display_queue),
                                   std::ref(queue_mutex), std::ref(display_running),
                                   std::ref(camera));

        size_t frame_count = 0;
        auto loop_start_time = std::chrono::high_resolution_clock::now();

        // 深度图显示优化：缓存深度范围，每100帧重新计算
        static int depth_frame_count = 0;
        static float cached_min_depth = 0.3f, cached_max_depth = 5.0f;

        while (display_running) {
            auto frame_start = std::chrono::high_resolution_clock::now();

            // 等待 RGB-D 帧对
            rs2::frameset frames = pipe.wait_for_frames();
            rs2::frame color_frame = frames.get_color_frame();
            rs2::depth_frame depth_frame = frames.get_depth_frame();

            if (!color_frame || !depth_frame) continue;

            // 将 RealSense 帧转换为 OpenCV Mat
            const int w = color_frame.as<rs2::video_frame>().get_width();
            const int h = color_frame.as<rs2::video_frame>().get_height();

            cv::Mat color_mat(h, w, CV_8UC3, const_cast<void*>(color_frame.get_data()));
            cv::cvtColor(color_mat, color_mat, cv::COLOR_RGB2BGR);

            // 深度图转为 uint16 格式
            const uint16_t* depth_data = reinterpret_cast<const uint16_t*>(depth_frame.get_data());
            cv::Mat depth_mat_raw(h, w, CV_16UC1, const_cast<uint16_t*>(depth_data));
            cv::Mat depth_mat = depth_mat_raw.clone();

            uint64_t timestamp = std::chrono::system_clock::now().time_since_epoch().count() / 1000;

            // *** 调用海参检测器（主线程，不阻塞显示） ***
            CucumberDetectionResult result = detector.processFrame(color_mat, depth_mat, timestamp);

            // 绘制检测结果
            draw_detection_on_image(color_mat, result);

            // *** 优化：深度图显示 - 缓存深度范围 ***
            cv::Mat depth_display;
            if (depth_frame_count++ % 100 == 0) {
                // 每100帧重新计算一次深度范围
                double minVal, maxVal;
                cv::minMaxLoc(depth_mat, &minVal, &maxVal);
                cached_min_depth = minVal;
                cached_max_depth = maxVal;
            }

            // 使用缓存的深度范围进行归一化
            depth_display = depth_mat.clone();
            if (cached_max_depth > cached_min_depth) {
                depth_display.convertTo(depth_display, CV_8U, 255.0 / (cached_max_depth - cached_min_depth),
                                       -cached_min_depth * 255.0 / (cached_max_depth - cached_min_depth));
            }
            cv::applyColorMap(depth_display, depth_display, cv::COLORMAP_TURBO);

            std::string hint = "Press ESC to exit";
            cv::putText(color_mat, hint, cv::Point(20, 30),
                       cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 0, 0), 2);
            cv::putText(depth_display, hint, cv::Point(20, 30),
                       cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 255, 255), 2);

            // 将待显示的帧推送到队列（非阻塞）
            {
                std::lock_guard<std::mutex> lock(queue_mutex);

                // 保持队列中最多1-2帧，避免队列堆积
                if (display_queue.size() < 2) {
                    DisplayFrame display_frame;
                    display_frame.rgb = color_mat;
                    display_frame.depth = depth_display;
                    display_frame.results.push_back(result);
                    display_queue.push(display_frame);
                }
            }

            frame_count++;

            // 计时
            auto frame_end = std::chrono::high_resolution_clock::now();
            double frame_time_ms = std::chrono::duration<double, std::milli>(frame_end - frame_start).count();
            if (frame_count % 100 == 0) {
                LOG(INFO) << "Frame " << frame_count << " processed in " << frame_time_ms << " ms";
            }
        }

        // ========== 清理资源 ==========
        LOG(INFO) << "Waiting for display thread to finish...";
        display_running = false;
        display_thread.join();
        LOG(INFO) << "Display thread joined";

        LOG(INFO) << "Cleaning up resources...";
        pipe.stop();
        cv::destroyAllWindows();

        // 输出统计信息
        std::cout << "\n=== 程序统计信息 ===" << std::endl;
        std::cout << "总帧数: " << frame_count << std::endl;
        if (frame_count > 0) {
            auto loop_end = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double>(loop_end - loop_start_time).count();
            std::cout << "平均 FPS: " << (frame_count / elapsed) << std::endl;
        }

        LOG(INFO) << "=== Sea Cucumber Detection System Finished ===";
        std::cout << "\n程序正常结束。" << std::endl;

        return 0;

    } catch (const rs2::error& e) {
        LOG(ERROR) << "RealSense Error: " << e.what();
        LOG(ERROR) << "Failed function: " << e.get_failed_function();
        return 1;

    } catch (const std::exception& e) {
        LOG(ERROR) << "Exception: " << e.what();
        return 1;
    }
}
