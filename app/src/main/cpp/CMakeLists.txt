cmake_minimum_required(VERSION 3.22.1)
project("depthpro2android")

# ====== 1. 配置并挂载 MNN 源码 ======
set(MNN_ROOT "E:/Android/AndroidProjects/MNN")

# 关闭分离编译：把核心库、OpenCL、Express(Module) 合并进同一个 libMNN.so，省去加载顺序烦恼
set(MNN_SEP_BUILD OFF CACHE BOOL "" FORCE)
set(MNN_OPENCL ON CACHE BOOL "" FORCE)
set(MNN_ARM82 ON CACHE BOOL "" FORCE)
set(MNN_BUILD_CONVERTER OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_DEMO OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_TEST OFF CACHE BOOL "" FORCE)
set(MNN_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
set(MNN_SUPPORT_BF16 ON CACHE BOOL "" FORCE)

add_subdirectory(${MNN_ROOT} ${CMAKE_BINARY_DIR}/mnn_build)

# ====== 2. 构建你的 JNI 库并链接 MNN & QNN ======
add_library(${CMAKE_PROJECT_NAME} SHARED
        native-lib.cpp
        QnnEngine.cpp)

target_include_directories(${CMAKE_PROJECT_NAME} PRIVATE
        ${MNN_ROOT}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR}/include/QNN)

target_link_libraries(${CMAKE_PROJECT_NAME}
        MNN
        android
        jnigraphics
        dl
        log)