#pragma once
#include <string>
#include <vector>
#include <cstdint>

class QnnEngine {
public:
    QnnEngine() = default;
    ~QnnEngine();

    // modelPath: .bin 离线模型路径
    // nativeLibDir: Android 应用的 nativeLibraryDir (用于设置 ADSP_LIBRARY_PATH)
    bool init(const std::string& modelPath, const std::string& nativeLibDir);

    // 高速通道：直接写入预分配的 uint16 输入缓冲并推理（零中间浮点转换）
    bool isU16FastPath() const;
    uint16_t* getInputBufferU16();
    const uint16_t* getOutputBufferU16() const;
    const uint16_t* getInputLutU16() const; // 256 项：RGB [0..255] -> 量化后 uint16
    float getOutputScale() const;
    int32_t getOutputOffset() const;
    bool inferPrepared();

    // 通用兼容通道（非 U16 模型时回退使用）
    bool infer(const float* inputNHWC, size_t inputBytes, float* outputDepth, size_t outputBytes);

    void release();

private:
    struct Impl;
    Impl* impl_ = nullptr;
};