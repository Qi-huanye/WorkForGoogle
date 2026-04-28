cmake_minimum_required(VERSION 3.10)
project(TensorRTCameraTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 查找 OpenCV
find_package(OpenCV REQUIRED)

# 查找 CUDA（推荐使用 CUDAToolkit，CMake 3.15+）
find_package(CUDAToolkit REQUIRED)

# 查找 glog（谷歌日志库）
find_package(glog REQUIRED)

# Eigen3
find_package(Eigen3 REQUIRED)
include_directories(${EIGEN3_INCLUDE_DIRS})

# 查找 librealsense
find_package(realsense2 REQUIRED)

# 查找 ZED SDK
set(CMAKE_PREFIX_PATH "/usr/local/zed" ${CMAKE_PREFIX_PATH})
find_package(ZED REQUIRED)

# 手动指定 TensorRT 路径（根据您的实际安装）
set(TENSORRT_ROOT "/usr/local/TensorRT-10.16.0.72")
set(TENSORRT_INCLUDE_DIR "${TENSORRT_ROOT}/include")
set(TENSORRT_LIBRARY "${TENSORRT_ROOT}/lib/libnvinfer.so")

# 打印路径以便调试
message(STATUS "TensorRT include: ${TENSORRT_INCLUDE_DIR}")
message(STATUS "TensorRT library: ${TENSORRT_LIBRARY}")
message(STATUS "CUDA include: ${CUDAToolkit_INCLUDE_DIRS}")
message(STATUS "OpenCV: ${OpenCV_FOUND}")
message(STATUS "realsense2: ${realsense2_FOUND}")

# ============ 核心库源文件 ============
set(CORE_SOURCES
    src/camera.cpp
    src/frame.cpp
    src/pointcloud.cpp
    src/pose_estimator.cpp
    src/detector.cpp
    src/sea_cucumber.cpp
    src/config.cpp
)

# ============ 可执行文件 1：TensorRT 引擎测试 ============

add_executable(tensorrt_camera test/test_engine.cpp ${CORE_SOURCES})

target_include_directories(tensorrt_camera PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${TENSORRT_INCLUDE_DIR}
    ${realsense2_INCLUDE_DIR}
    ${ZED_INCLUDE_DIRS}                 # 添加 ZED 头文件路径
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(tensorrt_camera
    ${OpenCV_LIBS}
    CUDA::cudart
    ${TENSORRT_LIBRARY}
    ${realsense2_LIBRARY}
    ${ZED_LIBRARIES}
    glog::glog
    Eigen3::Eigen
)

# ============ 可执行文件 2：海参检测系统主程序 ============
add_executable(sea_cucumber_main app/sea_cucumber_main.cpp ${CORE_SOURCES})

target_include_directories(sea_cucumber_main PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${TENSORRT_INCLUDE_DIR}
    ${realsense2_INCLUDE_DIR}
    ${ZED_INCLUDE_DIRS}                 # 添加 ZED 头文件路径
    ${PROJECT_SOURCE_DIR}/include
)

target_link_libraries(sea_cucumber_main
    ${OpenCV_LIBS}
    CUDA::cudart
    ${TENSORRT_LIBRARY}
    ${realsense2_LIBRARY}
    ${ZED_LIBRARIES}
    glog::glog
    Eigen3::Eigen
)

# ============ 可执行文件 3：ZED 深度一致性测试 ============
add_executable(test_zed_depth test/test_zed_depth.cpp)

target_include_directories(test_zed_depth PRIVATE
    ${OpenCV_INCLUDE_DIRS}
    ${CUDAToolkit_INCLUDE_DIRS}          # 添加 CUDA 头文件路径
    ${ZED_INCLUDE_DIRS}
    ${PROJECT_SOURCE_DIR}/include        # 如果测试需要其他头文件
)

target_link_libraries(test_zed_depth
    ${OpenCV_LIBS}
    ${ZED_LIBRARIES}
    CUDA::cudart                          # 链接 CUDA 运行时库
    glog::glog
)

