#pragma once
#ifndef DETECT_DETECTOR_H
#define DETECT_DETECTOR_H

//#include "sea_cucumber_detect/frame.h"
#include "sea_cucumber_detect/type.h"
#include "sea_cucumber_detect/camera.h"
#include "sea_cucumber_detect/common_include.h"


namespace sea_cucumber_detect{

    struct Detection;

    class TensorRTInference {
    public:
        EIGEN_MAKE_ALIGNED_OPERATOR_NEW
        typedef std::shared_ptr<TensorRTInference> DetectorPtr;

        TensorRTInference(const std::string& engine_path);
        ~TensorRTInference();

        // 执行推理，输入为 (1, 3, 640, 640) 的 float 数组，返回输出数据
        std::vector<float> infer(const float* input_data);

        // 获取输入/输出张量的形状信息（用于调试/后处理）
        nvinfer1::Dims getInputDims() const { return m_input_dims; }
        nvinfer1::Dims getOutputDims() const { return m_output_dims; }

        // ============ 辅助函数 ============
        static std::vector<float> preprocessImage(const cv::Mat& image, int target_size,
                                                float& scale, cv::Point& offset) {
            int img_h = image.rows;
            int img_w = image.cols;

            // letterbox 缩放
            scale = std::min(static_cast<float>(target_size) / img_w,
                            static_cast<float>(target_size) / img_h);
            int new_w = static_cast<int>(img_w * scale);
            int new_h = static_cast<int>(img_h * scale);

            cv::Mat resized;
            cv::resize(image, resized, cv::Size(new_w, new_h));

            // 创建画布并居中放置
            cv::Mat canvas(target_size, target_size, CV_8UC3, cv::Scalar(0, 0, 0));
            offset.x = (target_size - new_w) / 2;
            offset.y = (target_size - new_h) / 2;
            resized.copyTo(canvas(cv::Rect(offset.x, offset.y, new_w, new_h)));

            // BGR -> RGB
            cv::cvtColor(canvas, canvas, cv::COLOR_BGR2RGB);

            // 转换为 float 并归一化到 [0, 1]
            cv::Mat float_img;
            canvas.convertTo(float_img, CV_32FC3, 1.0 / 255.0);

            // HWC -> CHW 并展平为一维数组
            std::vector<cv::Mat> channels(3);
            cv::split(float_img, channels);
            std::vector<float> input_data(3 * target_size * target_size);
            for (int c = 0; c < 3; ++c) {
                std::memcpy(input_data.data() + c * target_size * target_size,
                            channels[c].data, target_size * target_size * sizeof(float));
            }
            return input_data;
        }

        static float computeIoU(const Detection& a, const Detection& b) {
            int x1 = std::max(a.x_min, b.x_min);
            int y1 = std::max(a.y_min, b.y_min);
            int x2 = std::min(a.x_max, b.x_max);
            int y2 = std::min(a.y_max, b.y_max);
            int inter_area = std::max(0, x2 - x1) * std::max(0, y2 - y1);
            int area_a = (a.x_max - a.x_min) * (a.y_max - a.y_min);
            int area_b = (b.x_max - b.x_min) * (b.y_max - b.y_min);
            float iou = static_cast<float>(inter_area) / (area_a + area_b - inter_area + 1e-6f);
            return iou;
        }

        static void applyNMS(std::vector<Detection>& detections, float iou_threshold) {
            // 按置信度降序排序
            std::sort(detections.begin(), detections.end(),
                    [](const Detection& a, const Detection& b) {
                        return a.confidence > b.confidence;
                    });

            std::vector<Detection> keep;
            while (!detections.empty()) {
                Detection best = detections.front();
                detections.erase(detections.begin());
                keep.push_back(best);

                std::vector<Detection> remaining;
                for (const auto& det : detections) {
                    if (computeIoU(best, det) < iou_threshold)
                        remaining.push_back(det);
                }
                detections = std::move(remaining);
            }
            detections = std::move(keep);
        }

        static std::vector<Detection> postprocessDetections(
                const float* output_data,
                const nvinfer1::Dims& output_dims,
                const cv::Size& original_size,
                float scale,
                const cv::Point& offset,
                float conf_threshold,
                float iou_threshold) {

            std::vector<Detection> detections;
            int img_w = original_size.width;
            int img_h = original_size.height;
            int offset_x = offset.x;
            int offset_y = offset.y;

            // 输出形状假设为 [batch, channels, anchors] 或类似结构
            // 我们根据 channels 维度判断输出格式
            int batch = output_dims.d[0];
            int channels = output_dims.d[1];
            int num_anchors = 1;
            for (int i = 2; i < output_dims.nbDims; ++i)
                num_anchors *= output_dims.d[i];

            if (channels == 5) {
                // 单类格式: [x, y, w, h, conf] * anchors
                for (int i = 0; i < num_anchors; ++i) {
                    float xc = output_data[0 * num_anchors + i];
                    float yc = output_data[1 * num_anchors + i];
                    float bw = output_data[2 * num_anchors + i];
                    float bh = output_data[3 * num_anchors + i];
                    float conf = output_data[4 * num_anchors + i];

                    if (conf < conf_threshold)
                        continue;

                    // 还原到原始图像坐标
                    float xc_orig = (xc - offset_x) / scale;
                    float yc_orig = (yc - offset_y) / scale;
                    float bw_orig = bw / scale;
                    float bh_orig = bh / scale;

                    int x1 = static_cast<int>(xc_orig - bw_orig * 0.5f);
                    int y1 = static_cast<int>(yc_orig - bh_orig * 0.5f);
                    int x2 = static_cast<int>(xc_orig + bw_orig * 0.5f);
                    int y2 = static_cast<int>(yc_orig + bh_orig * 0.5f);

                    // 边界裁剪
                    x1 = std::max(0, std::min(img_w, x1));
                    y1 = std::max(0, std::min(img_h, y1));
                    x2 = std::max(0, std::min(img_w, x2));
                    y2 = std::max(0, std::min(img_h, y2));

                    if (x2 > x1 && y2 > y1) {
                        detections.push_back({x1, y1, x2, y2, conf, 0});
                    }
                }
            }
            else if (channels == 84) {
                // 多类格式（如 COCO 80 类）: [x, y, w, h, 80 class scores] * anchors
                for (int i = 0; i < num_anchors; ++i) {
                    float xc = output_data[0 * num_anchors + i];
                    float yc = output_data[1 * num_anchors + i];
                    float bw = output_data[2 * num_anchors + i];
                    float bh = output_data[3 * num_anchors + i];

                    // 找出最大类别得分及类别ID
                    float max_score = 0.0f;
                    int class_id = -1;
                    for (int c = 0; c < 80; ++c) {
                        float score = output_data[(4 + c) * num_anchors + i];
                        if (score > max_score) {
                            max_score = score;
                            class_id = c;
                        }
                    }

                    if (max_score < conf_threshold)
                        continue;

                    float xc_orig = (xc - offset_x) / scale;
                    float yc_orig = (yc - offset_y) / scale;
                    float bw_orig = bw / scale;
                    float bh_orig = bh / scale;

                    int x1 = static_cast<int>(xc_orig - bw_orig * 0.5f);
                    int y1 = static_cast<int>(yc_orig - bh_orig * 0.5f);
                    int x2 = static_cast<int>(xc_orig + bw_orig * 0.5f);
                    int y2 = static_cast<int>(yc_orig + bh_orig * 0.5f);

                    x1 = std::max(0, std::min(img_w, x1));
                    y1 = std::max(0, std::min(img_h, y1));
                    x2 = std::max(0, std::min(img_w, x2));
                    y2 = std::max(0, std::min(img_h, y2));

                    if (x2 > x1 && y2 > y1) {
                        detections.push_back({x1, y1, x2, y2, max_score, class_id});
                    }
                }
            }
            else {
                std::cerr << "警告：未知输出通道数 " << channels << "，跳过" << std::endl;
                return {};
            }

            applyNMS(detections, iou_threshold);
            return detections;
        }

        static void drawDetections(cv::Mat& image, const std::vector<Detection>& detections) {
            for (const auto& det : detections) {
                cv::rectangle(image, cv::Point(det.x_min, det.y_min),
                            cv::Point(det.x_max, det.y_max), cv::Scalar(0, 255, 0), 2);
                std::string label = cv::format("%.2f", det.confidence);
                cv::putText(image, label, cv::Point(det.x_min, std::max(0, det.y_min - 5)),
                            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 2);
            }
        }

    private:
        void loadEngine(const std::string& engine_path);
        void setupBindings();
        void allocateBuffers();

        nvinfer1::ILogger* m_logger;
        nvinfer1::IRuntime* m_runtime;
        nvinfer1::ICudaEngine* m_engine;
        nvinfer1::IExecutionContext* m_context;

        std::string m_input_name;
        std::string m_output_name;
        nvinfer1::Dims m_input_dims;
        nvinfer1::Dims m_output_dims;

        size_t m_input_size;    // 输入数据字节数
        size_t m_output_size;   // 输出数据字节数

        float* m_h_input;       // 主机输入缓冲区
        float* m_h_output;      // 主机输出缓冲区
        void* m_d_input;        // 设备输入缓冲区
        void* m_d_output;       // 设备输出缓冲区

        cudaStream_t m_stream;
    };

    // 简单的日志记录器
    class Logger : public nvinfer1::ILogger {
    public:
        void log(Severity severity, const char* msg) noexcept override {
            if (severity <= Severity::kWARNING)
                std::cout << "[TensorRT] " << msg << std::endl;
        }
    };

}

#endif
