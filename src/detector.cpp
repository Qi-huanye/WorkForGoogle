#include "sea_cucumber_detect/detector.h"

namespace sea_cucumber_detect{
        TensorRTInference::TensorRTInference(const std::string& engine_path)
        : m_logger(new Logger),
        m_runtime(nullptr),
        m_engine(nullptr),
        m_context(nullptr),
        m_h_input(nullptr),
        m_h_output(nullptr),
        m_d_input(nullptr),
        m_d_output(nullptr) {
        loadEngine(engine_path);
        setupBindings();
        allocateBuffers();
    }

    TensorRTInference::~TensorRTInference() {
        if (m_stream) cudaStreamDestroy(m_stream);
        if (m_h_input) cudaFreeHost(m_h_input);
        if (m_h_output) cudaFreeHost(m_h_output);
        if (m_d_input) cudaFree(m_d_input);
        if (m_d_output) cudaFree(m_d_output);
        if (m_context) delete m_context;
        if (m_engine) delete m_engine;
        if (m_runtime) delete m_runtime;
        delete m_logger;
    }

    void TensorRTInference::loadEngine(const std::string& engine_path) {
        std::ifstream file(engine_path, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("无法打开引擎文件: " + engine_path);
        }

        file.seekg(0, std::ios::end);
        size_t size = file.tellg();
        file.seekg(0, std::ios::beg);

        std::vector<char> buffer(size);
        file.read(buffer.data(), size);
        file.close();

        m_runtime = nvinfer1::createInferRuntime(*m_logger);
        if (!m_runtime) {
            throw std::runtime_error("创建 TensorRT Runtime 失败");
        }

        m_engine = m_runtime->deserializeCudaEngine(buffer.data(), size);
        if (!m_engine) {
            throw std::runtime_error("反序列化 TensorRT 引擎失败");
        }

        m_context = m_engine->createExecutionContext();
        if (!m_context) {
            throw std::runtime_error("创建 ExecutionContext 失败");
        }

        std::cout << "✓ TensorRT 引擎加载成功" << std::endl;
    }

    void TensorRTInference::setupBindings() {
        int num_io = m_engine->getNbIOTensors();
        for (int i = 0; i < num_io; ++i) {
            std::string name = m_engine->getIOTensorName(i);
            nvinfer1::TensorIOMode mode = m_engine->getTensorIOMode(name.c_str());
            nvinfer1::Dims dims = m_engine->getTensorShape(name.c_str());

            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                m_input_name = name;
                m_input_dims = dims;
            } else {
                m_output_name = name;
                m_output_dims = dims;
            }
        }

        std::cout << "  输入: " << m_input_name << " [";
        for (int i = 0; i < m_input_dims.nbDims; ++i)
            std::cout << m_input_dims.d[i] << (i < m_input_dims.nbDims - 1 ? ", " : "");
        std::cout << "]" << std::endl;

        std::cout << "  输出: " << m_output_name << " [";
        for (int i = 0; i < m_output_dims.nbDims; ++i)
            std::cout << m_output_dims.d[i] << (i < m_output_dims.nbDims - 1 ? ", " : "");
        std::cout << "]" << std::endl;
    }

    void TensorRTInference::allocateBuffers() {
        // 计算输入/输出元素数量
        auto volume = [](const nvinfer1::Dims& dims) -> size_t {
            size_t v = 1;
            for (int i = 0; i < dims.nbDims; ++i)
                v *= dims.d[i];
            return v;
        };

        m_input_size = volume(m_input_dims) * sizeof(float);
        m_output_size = volume(m_output_dims) * sizeof(float);

        // 分配固定内存（页锁定内存，用于加速传输）
        cudaMallocHost(&m_h_input, m_input_size);
        cudaMallocHost(&m_h_output, m_output_size);

        // 分配设备内存
        cudaMalloc(&m_d_input, m_input_size);
        cudaMalloc(&m_d_output, m_output_size);

        // 创建 CUDA 流
        cudaStreamCreate(&m_stream);
    }

    std::vector<float> TensorRTInference::infer(const float* input_data) {
        // 将输入数据拷贝到固定内存
        std::memcpy(m_h_input, input_data, m_input_size);

        // 异步传输到设备
        cudaMemcpyAsync(m_d_input, m_h_input, m_input_size, cudaMemcpyHostToDevice, m_stream);

        // 设置张量地址（TensorRT 10.x 新 API）
        m_context->setTensorAddress(m_input_name.c_str(), m_d_input);
        m_context->setTensorAddress(m_output_name.c_str(), m_d_output);

        // 执行推理
        if (!m_context->enqueueV3(m_stream)) {
            throw std::runtime_error("TensorRT 推理执行失败");
        }

        // 异步传输回主机
        cudaMemcpyAsync(m_h_output, m_d_output, m_output_size, cudaMemcpyDeviceToHost, m_stream);

        // 同步流
        cudaStreamSynchronize(m_stream);

        // 将输出数据拷贝到 vector 返回
        size_t num_elements = m_output_size / sizeof(float);
        std::vector<float> output(m_h_output, m_h_output + num_elements);
        return output;
    }
}
