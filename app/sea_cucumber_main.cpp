#include <iostream>
#include <iomanip>
#include <chrono>
#include <memory>
#include <thread>
#include <queue>
#include <mutex>
#include <atomic>

// 相机 SDK 头文件
#include <librealsense2/rs.hpp>
#include <sl/Camera.hpp>          // ZED SDK

#include <opencv2/opencv.hpp>
#include <glog/logging.h>

#include "sea_cucumber_detect/sea_cucumber.h"
#include "sea_cucumber_detect/camera.h"
#include "sea_cucumber_detect/config.h"
#include "sea_cucumber_detect/type.h"

using namespace sea_cucumber_detect;

// ============ 显示线程 ============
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
            if (!frame_to_display.results.empty() || !frame_to_display.detections.empty()) {
                SeaCucumberDetector::drawResults(frame_to_display.rgb,
                                                 frame_to_display.results,
                                                 frame_to_display.detections,
                                                 camera, true);
            }
            cv::imshow("RGB Stream", frame_to_display.rgb);
            char key = static_cast<char>(cv::waitKey(1));
            if (key == 27) {
                running = false;
                LOG(INFO) << "ESC pressed, stopping...";
            }
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    LOG(INFO) << "Display thread exited";
}

// ============ 从 RealSense 创建 Camera 对象 ============
Camera createCameraFromRealSense(const rs2::pipeline_profile& profile) {
    auto color_stream = profile.get_stream(RS2_STREAM_COLOR);
    auto color_video = color_stream.as<rs2::video_stream_profile>();
    auto color_intrinsics = color_video.get_intrinsics();

    auto depth_stream = profile.get_stream(RS2_STREAM_DEPTH);
    auto depth_video = depth_stream.as<rs2::video_stream_profile>();
    auto depth_intrinsics = depth_video.get_intrinsics();

    IntrinsicParams rgb_params, depth_params;
    rgb_params.fx = color_intrinsics.fx;
    rgb_params.fy = color_intrinsics.fy;
    rgb_params.cx = color_intrinsics.ppx;
    rgb_params.cy = color_intrinsics.ppy;
    rgb_params.width = color_video.width();
    rgb_params.height = color_video.height();
    for (int i = 0; i < 5; ++i) rgb_params.distortion_coeffs.push_back(color_intrinsics.coeffs[i]);

    depth_params.fx = depth_intrinsics.fx;
    depth_params.fy = depth_intrinsics.fy;
    depth_params.cx = depth_intrinsics.ppx;
    depth_params.cy = depth_intrinsics.ppy;
    depth_params.width = depth_video.width();
    depth_params.height = depth_video.height();
    for (int i = 0; i < 5; ++i) depth_params.distortion_coeffs.push_back(depth_intrinsics.coeffs[i]);

    SE3 T_rgb_to_depth;   // 默认单位变换（RealSense 已对齐）
    Camera camera(rgb_params, depth_params, T_rgb_to_depth, 0.001f);
    camera.setDepthRange(0.1f, 10.0f);
    LOG(INFO) << "Camera (RealSense) created, RGB size=" << rgb_params.width << "x" << rgb_params.height
              << ", Depth size=" << depth_params.width << "x" << depth_params.height;
    return camera;
}

// ============ 从 ZED 创建 Camera 对象 ============
Camera createCameraFromZED(const sl::Camera& zed) {
    auto calib = zed.getCameraInformation().camera_configuration.calibration_parameters;

    IntrinsicParams rgb_params, depth_params;
    // RGB 内参（左目）s
    rgb_params.fx = calib.left_cam.fx;
    rgb_params.fy = calib.left_cam.fy;
    rgb_params.cx = calib.left_cam.cx;
    rgb_params.cy = calib.left_cam.cy;
    rgb_params.width = calib.left_cam.image_size.width;
    rgb_params.height = calib.left_cam.image_size.height;


    // ZED 畸变系数：k1, k2, p1, p2, k3
    rgb_params.distortion_coeffs = {
        calib.left_cam.disto[0], calib.left_cam.disto[1],
        calib.left_cam.disto[2], calib.left_cam.disto[3],
        calib.left_cam.disto[4]
    };

    // 深度相机内参（与 RGB 相同，通常如此）
    depth_params = rgb_params;

    // RGB 到深度变换：ZED 已经对齐，可以使用单位变换
    SE3 T_rgb_to_depth= SE3();

    // 深度缩放因子：ZED 深度图若设置为 METER 单位，则 scale = 1.0
    Camera camera(rgb_params, depth_params, T_rgb_to_depth, 0.001f);
    camera.setDepthRange(0.1f, 10.0f);
    LOG(INFO) << "Camera (ZED) created, size=" << rgb_params.width << "x" << rgb_params.height
              << ", principal point=(" << rgb_params.cx << ", " << rgb_params.cy << ")";
    return camera;
}

// ============ 辅助绘图函数 ============
void drawDetectionOnImage(cv::Mat& rgb_image, const CucumberDetectionResult& result) {
    if (!result.valid) {
        cv::putText(rgb_image, "No Detection", cv::Point(20, 60),
                    cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2);
        return;
    }
    std::string pos_text = cv::format("Pos: (%.2f, %.2f, %.2f) m",
                                      result.position(0), result.position(1), result.position(2));
    std::string quat_text = cv::format("Quat: (%.2f, %.2f, %.2f, %.2f)",
                                       result.quaternion.w(), result.quaternion.x(),
                                       result.quaternion.y(), result.quaternion.z());
    std::string conf_text = cv::format("Confidence: %.2f", result.confidence);
    cv::putText(rgb_image, pos_text, cv::Point(20, 60), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 1);
    cv::putText(rgb_image, quat_text, cv::Point(20, 90), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 1);
    cv::putText(rgb_image, conf_text, cv::Point(20, 120), cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 0), 1);
}

// ============ 主函数 ============
int main(int argc, char* argv[]) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_logtostderr = 1;
    FLAGS_minloglevel = 0;
    LOG(INFO) << "=== Sea Cucumber Detection System Started ===";

    try {
        // ---------- 加载配置 ----------
        std::string config_file = "../config/default.yaml";
        if (!Config::SetParameterFile(config_file)) {
            LOG(WARNING) << "Failed to load config file: " << config_file << ". Using defaults.";
        } else {
            LOG(INFO) << "Configuration loaded";
        }

        std::string engine_path = Config::Get<std::string>("engine_path");
        float conf_threshold = Config::Get<double>("conf_threshold");
        float nms_threshold = Config::Get<double>("nms_threshold");
        float outlier_radius = Config::Get<double>("outlier_radius") / 1000.0f;
        int min_neighbors = Config::Get<int>("min_neighbors");
        float min_depth = Config::Get<double>("min_depth");
        float max_depth = Config::Get<double>("max_depth");

        int camera_type = Config::Get<int>("camera_type");
        LOG(INFO) << "Camera type: " << camera_type;

        // ---------- 相机初始化 & 主循环 ----------
        Camera camera;
        SeaCucumberDetector detector;
        std::queue<DisplayFrame> display_queue;
        std::mutex queue_mutex;
        std::atomic<bool> display_running(true);
        size_t frame_count = 0;
        auto loop_start_time = std::chrono::high_resolution_clock::now();

        // ---------- 分支 1：RealSense ----------
        if (camera_type == 1) {
            LOG(INFO) << "Initializing RealSense camera...";
            rs2::context ctx;
            auto devices = ctx.query_devices();
            if (devices.size() == 0)
                throw std::runtime_error("No RealSense device found.");
            rs2::config cfg;
            // 不再从配置文件读取分辨率/帧率，仅通过 API 启用流，让 pipeline 选择默认配置
            cfg.enable_stream(RS2_STREAM_COLOR, RS2_FORMAT_RGB8);
            cfg.enable_stream(RS2_STREAM_DEPTH, RS2_FORMAT_Z16);
            rs2::pipeline pipe;
            rs2::pipeline_profile profile = pipe.start(cfg);
            
            // 打印实际使用的分辨率
            auto color_stream = profile.get_stream(RS2_STREAM_COLOR).as<rs2::video_stream_profile>();
            auto depth_stream = profile.get_stream(RS2_STREAM_DEPTH).as<rs2::video_stream_profile>();
            LOG(INFO) << "RealSense RGB: " << color_stream.width() << "x" << color_stream.height()
                      << " @ " << color_stream.fps() << " fps";
            LOG(INFO) << "RealSense Depth: " << depth_stream.width() << "x" << depth_stream.height()
                      << " @ " << depth_stream.fps() << " fps";
            
            camera = createCameraFromRealSense(profile);
            if (!camera.isCalibrated()) throw std::runtime_error("Camera calibration failed");

            if (!detector.initialize(engine_path, camera))
                throw std::runtime_error("Detector init failed");
            detector.setDetectionParams(conf_threshold, nms_threshold);
            detector.setPointCloudParams(outlier_radius, min_neighbors);
            detector.setDepthRange(min_depth, max_depth);
            detector.setFusionRayWeight(Config::Get<double>("fusion_ray_weight"));

            cv::namedWindow("RGB Stream", cv::WINDOW_AUTOSIZE);
            std::thread display_thread(displayWorkerThread, std::ref(display_queue),
                                       std::ref(queue_mutex), std::ref(display_running),
                                       std::ref(camera));

            rs2::align align_to_color(RS2_STREAM_COLOR);
            while (display_running) {
                rs2::frameset frames = pipe.wait_for_frames();
                auto aligned = align_to_color.process(frames);
                rs2::frame color_frame = aligned.get_color_frame();
                rs2::depth_frame depth_frame = aligned.get_depth_frame();
                if (!color_frame || !depth_frame) continue;

                int h = color_frame.as<rs2::video_frame>().get_height();
                int w = color_frame.as<rs2::video_frame>().get_width();
                cv::Mat color_mat(h, w, CV_8UC3, const_cast<void*>(color_frame.get_data()));
                cv::cvtColor(color_mat, color_mat, cv::COLOR_RGB2BGR);
                const uint16_t* depth_data = reinterpret_cast<const uint16_t*>(depth_frame.get_data());
                cv::Mat depth_mat(h, w, CV_16UC1, const_cast<uint16_t*>(depth_data));
                depth_mat = depth_mat.clone();

                uint64_t ts = std::chrono::system_clock::now().time_since_epoch().count() / 1000;
                CucumberDetectionResult result = detector.processFrame(color_mat, depth_mat, depth_frame, ts);
                drawDetectionOnImage(color_mat, result);
                cv::putText(color_mat, "Press ESC to exit", cv::Point(20, 30),
                            cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 0, 0), 2);

                {
                    std::lock_guard<std::mutex> lock(queue_mutex);
                    if (display_queue.size() < 2) {
                        DisplayFrame disp;
                        disp.rgb = color_mat;
                        disp.results.push_back(result);
                        disp.detections = detector.getLastDetections();
                        display_queue.push(disp);
                    }
                }
                frame_count++;
            }
            display_running = false;
            display_thread.join();
            pipe.stop();
        }
        // ---------- 分支 2：ZED ----------
        else if (camera_type == 2) {
            LOG(INFO) << "Initializing ZED camera...";
            sl::Camera zed;
            sl::InitParameters init_params;
            init_params.camera_resolution = sl::RESOLUTION::HD720;
            init_params.depth_mode = sl::DEPTH_MODE::ULTRA;
            init_params.coordinate_units = sl::UNIT::METER;
            init_params.depth_minimum_distance = min_depth;
            init_params.depth_maximum_distance = max_depth;
            init_params.depth_stabilization = 2;
            init_params.sdk_verbose = false;

            sl::ERROR_CODE err = zed.open(init_params);
            if (err != sl::ERROR_CODE::SUCCESS) {
                throw std::runtime_error("ZED open failed: " + std::to_string(static_cast<int>(err)));
            }

            sl::RuntimeParameters rt_params;
            rt_params.confidence_threshold = 50;
            rt_params.enable_depth = true;

            camera = createCameraFromZED(zed);
            if (!camera.isCalibrated()) throw std::runtime_error("ZED calibration invalid");
            // 调试：打印相机内参详细信息
            auto rgb_intr = camera.getRGBIntrinsics();
            LOG(INFO) << "=== RGB Intrinsics ===";
            LOG(INFO) << "fx=" << rgb_intr.fx << ", fy=" << rgb_intr.fy;
            LOG(INFO) << "cx=" << rgb_intr.cx << ", cy=" << rgb_intr.cy;
            LOG(INFO) << "width=" << rgb_intr.width << ", height=" << rgb_intr.height;
            LOG(INFO) << "distortion=[" << rgb_intr.distortion_coeffs[0] << ", "
                      << rgb_intr.distortion_coeffs[1] << ", "
                      << rgb_intr.distortion_coeffs[2] << ", "
                      << rgb_intr.distortion_coeffs[3] << ", "
                      << rgb_intr.distortion_coeffs[4] << "]";
            LOG(INFO) << "depth_scale=" << camera.depth_scale_;

            if (!detector.initialize(engine_path, camera))
                throw std::runtime_error("Detector init failed");
            detector.setDetectionParams(conf_threshold, nms_threshold);
            detector.setPointCloudParams(outlier_radius, min_neighbors);
            detector.setDepthRange(min_depth, max_depth);
            detector.setFusionRayWeight(Config::Get<double>("fusion_ray_weight"));

            cv::namedWindow("RGB Stream", cv::WINDOW_AUTOSIZE);
            std::thread display_thread(displayWorkerThread, std::ref(display_queue),
                                       std::ref(queue_mutex), std::ref(display_running),
                                       std::ref(camera));

            // sl::Mat zed_rgb, zed_depth, zed_xyz;
            // while (display_running) {
            //     if (zed.grab() != sl::ERROR_CODE::SUCCESS) continue;

            //     zed.retrieveImage(zed_rgb, sl::VIEW::LEFT);
            //     zed.retrieveMeasure(zed_depth, sl::MEASURE::DEPTH);
            //     zed.retrieveMeasure(zed_xyz, sl::MEASURE::XYZ);

            //     // 调试：检查图像和点云的尺寸是否一致
            //     static bool logged = false;
            //     if (!logged) {
            //         LOG(INFO) << "ZED RGB size: " << zed_rgb.getWidth() << "x" << zed_rgb.getHeight();
            //         LOG(INFO) << "ZED Depth size: " << zed_depth.getWidth() << "x" << zed_depth.getHeight();
            //         LOG(INFO) << "ZED XYZ size: " << zed_xyz.getWidth() << "x" << zed_xyz.getHeight();

            //         // 检查点云前几个点
            //         auto* xyz_ptr = zed_xyz.getPtr<sl::float3>();
            //         LOG(INFO) << "First point cloud (0,0): (" << xyz_ptr[0].x << ", " << xyz_ptr[0].y << ", " << xyz_ptr[0].z << ")";
            //         int center_idx = zed_xyz.getHeight()/2 * zed_xyz.getWidth() + zed_xyz.getWidth()/2;
            //         LOG(INFO) << "Center point cloud: (" << xyz_ptr[center_idx].x << ", "
            //                   << xyz_ptr[center_idx+1] << ", " << xyz_ptr[center_idx+2] << ")";
            //         logged = true;
            //     }

            //     cv::Mat rgb_bgra(zed_rgb.getHeight(), zed_rgb.getWidth(), CV_8UC4, zed_rgb.getPtr<sl::uchar1>());
            //     cv::Mat rgb_bgr;
            //     cv::cvtColor(rgb_bgra, rgb_bgr, cv::COLOR_BGRA2BGR);

            //     cv::Mat depth_float(zed_depth.getHeight(), zed_depth.getWidth(), CV_32FC1, zed_depth.getPtr<float>());
            //     cv::medianBlur(depth_float, depth_float, 5);
            //     cv::Mat depth_mm;
            //     depth_float.convertTo(depth_mm, CV_16UC1, 1000.0);

            //     uint64_t ts = std::chrono::system_clock::now().time_since_epoch().count() / 1000;
            //     CucumberDetectionResult result = detector.processFrame(rgb_bgr, depth_mm, zed_xyz, ts);
            //     drawDetectionOnImage(rgb_bgr, result);
            //     cv::putText(rgb_bgr, "Press ESC to exit", cv::Point(20, 30),
            //                 cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 0, 0), 2);



            sl::Mat zed_rgb, zed_depth;  // 不再需要 zed_xyz
            while (display_running) {
                if (zed.grab() != sl::ERROR_CODE::SUCCESS) continue;

                zed.retrieveImage(zed_rgb, sl::VIEW::LEFT);
                zed.retrieveMeasure(zed_depth, sl::MEASURE::DEPTH);

                // RGB 处理
                cv::Mat rgb_bgra(zed_rgb.getHeight(), zed_rgb.getWidth(), CV_8UC4, zed_rgb.getPtr<sl::uchar1>());
                cv::Mat rgb_bgr;
                cv::cvtColor(rgb_bgra, rgb_bgr, cv::COLOR_BGRA2BGR);

                // 深度处理：转为 float，中值滤波，再转为 uint16 毫米
                cv::Mat depth_float(zed_depth.getHeight(), zed_depth.getWidth(), CV_32FC1, zed_depth.getPtr<float>());
                cv::medianBlur(depth_float, depth_float, 5);   // 中值滤波去噪

                cv::Mat depth_mm;
                depth_float.convertTo(depth_mm, CV_16UC1, 1000.0);  // 米 → 毫米

                uint64_t ts = std::chrono::system_clock::now().time_since_epoch().count() / 1000;

                // *** 关键修改：使用基于深度图自投影的重载，不再传 zed_xyz ***
                CucumberDetectionResult result = detector.processFrame(rgb_bgr, depth_mm, ts);

                drawDetectionOnImage(rgb_bgr, result);
                cv::putText(rgb_bgr, "Press ESC to exit", cv::Point(20, 30),
                            cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(255, 0, 0), 2);

                {
                    std::lock_guard<std::mutex> lock(queue_mutex);
                    if (display_queue.size() < 2) {
                        DisplayFrame disp;
                        disp.rgb = rgb_bgr;
                        disp.results.push_back(result);
                        disp.detections = detector.getLastDetections();
                        display_queue.push(disp);
                    }
                }
                frame_count++;
            }
            display_running = false;
            display_thread.join();
            zed.close();
        }
        else {
            LOG(ERROR) << "Unsupported camera_type: " << camera_type << " (must be 1 or 2)";
        }

        cv::destroyAllWindows();
        auto loop_end = std::chrono::high_resolution_clock::now();
        double elapsed = std::chrono::duration<double>(loop_end - loop_start_time).count();
        std::cout << "\n=== Statistics ===\n";
        std::cout << "Total frames: " << frame_count << "\n";
        if (frame_count > 0) std::cout << "Average FPS: " << (frame_count / elapsed) << "\n";
        LOG(INFO) << "System finished normally.";
        return 0;
    }
    catch (const std::exception& e) {
        LOG(ERROR) << "Exception: " << e.what();
        return 1;
    }
}