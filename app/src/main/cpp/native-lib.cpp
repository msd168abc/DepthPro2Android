#include <jni.h>
#include <android/bitmap.h>
#include <string>
#include <vector>
#include <memory>
#include <chrono>
#include <cmath>
#include <algorithm>
#include <mutex>
#include <sstream>
#include <iomanip>
#include <MNN/MNNDefine.h>
#include <MNN/Interpreter.hpp>
#include <MNN/expr/Module.hpp>
#include <MNN/expr/Executor.hpp>
#include <MNN/expr/ExprCreator.hpp>
#include "QnnEngine.hpp"

using namespace MNN::Express;

static std::mutex gMutex;
static std::shared_ptr<Executor::RuntimeManager> gRtmgr;
static std::shared_ptr<Module> gModule;
static bool gCacheSaved = false;

static std::unique_ptr<QnnEngine> gQnn;
static bool gUseQnn = false;
static std::vector<float> gQnnInBuf;
static std::vector<float> gQnnOutBuf;

// 预计算 256 级伪彩查找表
static uint32_t gColorLut[256];
static std::once_flag gColorLutOnce;

// Google 官方 Turbo 伪彩色查找表 (蓝 -> 青 -> 绿 -> 黄 -> 红，过渡更平滑无色带)
static void initColorLut() {
    std::call_once(gColorLutOnce, []() {
        for (int i = 0; i < 256; ++i) {
            float x = i / 255.0f;
            float x2 = x * x;
            float x3 = x2 * x;
            float x4 = x2 * x2;
            float x5 = x4 * x;

            float r = 0.13572138f + 4.61539260f * x - 42.66032258f * x2
                      + 132.13108234f * x3 - 152.94239396f * x4 + 59.28637943f * x5;
            float g = 0.09140261f + 2.19418839f * x + 4.84296658f * x2
                      - 14.18503333f * x3 + 4.27729857f * x4 + 2.82956604f * x5;
            float b = 0.10667330f + 12.64194608f * x - 60.58204836f * x2
                      + 110.36276771f * x3 - 89.90310912f * x4 + 27.34824973f * x5;

            uint32_t R = static_cast<uint32_t>(std::max(0.0f, std::min(1.0f, r)) * 255.0f);
            uint32_t G = static_cast<uint32_t>(std::max(0.0f, std::min(1.0f, g)) * 255.0f);
            uint32_t B = static_cast<uint32_t>(std::max(0.0f, std::min(1.0f, b)) * 255.0f);
            gColorLut[i] = (0xFFu << 24) | (B << 16) | (G << 8) | R;
        }
    });
}

// 绘制 640x480 十字准星（臂长 10px，线宽 3px）
static inline void drawCrosshair(uint32_t* rgba, int W, int H, int cx, int cy) {
    constexpr int arm = 10;
    constexpr int halfThick = 1;

    for (int d = -arm; d <= arm; ++d) {
        for (int t = -halfThick; t <= halfThick; ++t) {
            int hx = cx + d, hy = cy + t;
            if (hx >= 0 && hx < W && hy >= 0 && hy < H) {
                rgba[hy * W + hx] = 0xFFFFFFFFu;
            }
            int vx = cx + t, vy = cy + d;
            if (vx >= 0 && vx < W && vy >= 0 && vy < H) {
                rgba[vy * W + vx] = 0xFFFFFFFFu;
            }
        }
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_depthpro2android_MainActivity_initModel(
        JNIEnv* env,
        jobject /* this */,
        jstring jModelPath,
        jstring jExtraPath,
        jboolean useQnn) {

    initColorLut();
    std::lock_guard<std::mutex> lock(gMutex);
    gUseQnn = (useQnn == JNI_TRUE);

    const char* modelPath = env->GetStringUTFChars(jModelPath, nullptr);
    const char* extraPath = env->GetStringUTFChars(jExtraPath, nullptr);
    bool ok = false;

    if (gUseQnn) {
        gQnn = std::make_unique<QnnEngine>();
        ok = gQnn->init(modelPath, extraPath);
    } else {
        MNN::ScheduleConfig sConfig;
        sConfig.type = MNN_FORWARD_OPENCL;
        sConfig.mode = MNN_GPU_TUNING_FAST | MNN_GPU_MEMORY_BUFFER;

        MNN::BackendConfig bConfig;
        bConfig.precision = MNN::BackendConfig::Precision_High;
        bConfig.power = MNN::BackendConfig::Power_High;
        sConfig.backendConfig = &bConfig;

        gRtmgr.reset(Executor::RuntimeManager::createRuntimeManager(sConfig));
        gRtmgr->setCache(extraPath);
        gCacheSaved = false;

        Module::Config mConfig;
        mConfig.shapeMutable = false;
        gModule.reset(Module::load({"frame"}, {"inverse_depth"}, modelPath, gRtmgr, &mConfig));
        ok = (gModule != nullptr);
    }

    env->ReleaseStringUTFChars(jModelPath, modelPath);
    env->ReleaseStringUTFChars(jExtraPath, extraPath);
    return ok ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_example_depthpro2android_MainActivity_processFrame(
        JNIEnv* env,
        jobject /* this */,
        jobject yBufObj,
        jobject uBufObj,
        jobject vBufObj,
        jint width,
        jint height,
        jint yRowStride,
        jint uvRowStride,
        jint uvPixelStride,
        jfloat normFocal,
        jstring jFocalSource,
        jobject outBitmap) {

    std::lock_guard<std::mutex> lock(gMutex);
    if (gUseQnn ? !gQnn : !gModule) {
        return env->NewStringUTF("Model not loaded");
    }

    auto t0 = std::chrono::steady_clock::now();

    const uint8_t* yPtr = static_cast<const uint8_t*>(env->GetDirectBufferAddress(yBufObj));
    const uint8_t* uPtr = static_cast<const uint8_t*>(env->GetDirectBufferAddress(uBufObj));
    const uint8_t* vPtr = static_cast<const uint8_t*>(env->GetDirectBufferAddress(vBufObj));
    if (!yPtr || !uPtr || !vPtr) {
        return env->NewStringUTF("Invalid YUV buffer");
    }

    const int H = height, W = width;
    const int planeSize = H * W;
    const int cx = W / 2, cy = H / 2;
    float centerDistM = 99.9f;

    if (gUseQnn && gQnn->isU16FastPath()) {
        // ====== QNN U16 极速通道：YUV -> uint16 LUT 直写 + uint16 整数直出伪彩 ======
        uint16_t* dstU16 = gQnn->getInputBufferU16();
        const uint16_t* inLut = gQnn->getInputLutU16();

        for (int y = 0; y < H; ++y) {
            const uint8_t* yRow = yPtr + y * yRowStride;
            const int uvOff = (y >> 1) * uvRowStride;
            uint16_t* dstRow = dstU16 + y * W * 3;
            for (int x = 0; x < W; ++x) {
                int Y = yRow[x];
                int uvIdx = uvOff + (x >> 1) * uvPixelStride;
                int U = uPtr[uvIdx] - 128;
                int V = vPtr[uvIdx] - 128;

                int r = Y + ((1436 * V) >> 10);
                int g = Y - ((352 * U + 731 * V) >> 10);
                int b = Y + ((1815 * U) >> 10);
                r = (r < 0) ? 0 : (r > 255 ? 255 : r);
                g = (g < 0) ? 0 : (g > 255 ? 255 : g);
                b = (b < 0) ? 0 : (b > 255 ? 255 : b);

                dstRow[0] = inLut[r];
                dstRow[1] = inLut[g];
                dstRow[2] = inLut[b];
                dstRow += 3;
            }
        }

        if (!gQnn->inferPrepared()) {
            return env->NewStringUTF("QNN infer failed");
        }

        const uint16_t* outU16 = gQnn->getOutputBufferU16();

        // 1. 直接在 uint16 上求全局 min / max
        uint16_t minQ = 65535, maxQ = 0;
        for (int i = 0; i < planeSize; ++i) {
            uint16_t q = outU16[i];
            if (q < minQ) minQ = q;
            if (q > maxQ) maxQ = q;
        }
        uint32_t spanQ = (maxQ > minQ) ? static_cast<uint32_t>(maxQ - minQ) : 1u;

        // 2. 仅对中心 5x5 均值做一次反量化计算物理距离
        uint32_t centerSumQ = 0;
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                centerSumQ += outU16[(cy + dy) * W + (cx + dx)];
            }
        }
        float centerAvgQ = centerSumQ * (1.0f / 25.0f);
        float centerInv = (centerAvgQ + gQnn->getOutputOffset()) * gQnn->getOutputScale();
        if (centerInv > 1e-4f) {
            centerDistM = normFocal / centerInv;
        }

        // 3. 整数查表渲染伪彩到 Bitmap
        void* pixels = nullptr;
        if (AndroidBitmap_lockPixels(env, outBitmap, &pixels) == ANDROID_BITMAP_RESULT_SUCCESS) {
            uint32_t* rgba = static_cast<uint32_t*>(pixels);
            for (int i = 0; i < planeSize; ++i) {
                uint32_t idx = (static_cast<uint32_t>(outU16[i] - minQ) * 255u) / spanQ;
                rgba[i] = gColorLut[idx];
            }
            drawCrosshair(rgba, W, H, cx, cy);
            AndroidBitmap_unlockPixels(env, outBitmap);
        }
    } else {
        // ====== MNN OpenCL 分支（或非 U16 QNN 回退） ======
        const float inv255 = 1.0f / 255.0f;
        const float* outPtr = nullptr;
        std::vector<VARP> mnnOuts;

        if (gUseQnn) {
            gQnnInBuf.resize(planeSize * 3);
            gQnnOutBuf.resize(planeSize);
            for (int y = 0; y < H; ++y) {
                int yOff = y * yRowStride;
                int uvOff = (y >> 1) * uvRowStride;
                int rowIdx = y * W;
                for (int x = 0; x < W; ++x) {
                    int Y = yPtr[yOff + x];
                    int uvIdx = uvOff + (x >> 1) * uvPixelStride;
                    int U = uPtr[uvIdx] - 128;
                    int V = vPtr[uvIdx] - 128;
                    int r = std::max(0, std::min(255, Y + ((1436 * V) >> 10)));
                    int g = std::max(0, std::min(255, Y - ((352 * U + 731 * V) >> 10)));
                    int b = std::max(0, std::min(255, Y + ((1815 * U) >> 10)));
                    int dstIdx = (rowIdx + x) * 3;
                    gQnnInBuf[dstIdx]     = r * inv255;
                    gQnnInBuf[dstIdx + 1] = g * inv255;
                    gQnnInBuf[dstIdx + 2] = b * inv255;
                }
            }
            if (!gQnn->infer(gQnnInBuf.data(), gQnnInBuf.size() * sizeof(float),
                             gQnnOutBuf.data(), gQnnOutBuf.size() * sizeof(float))) {
                return env->NewStringUTF("QNN infer failed");
            }
            outPtr = gQnnOutBuf.data();
        } else {
            auto input = _Input({1, 3, H, W}, NCHW, halide_type_of<float>());
            float* dst = input->writeMap<float>();
            float* dstR = dst;
            float* dstG = dst + planeSize;
            float* dstB = dst + planeSize * 2;
            for (int y = 0; y < H; ++y) {
                int yOff = y * yRowStride;
                int uvOff = (y >> 1) * uvRowStride;
                int rowIdx = y * W;
                for (int x = 0; x < W; ++x) {
                    int Y = yPtr[yOff + x];
                    int uvIdx = uvOff + (x >> 1) * uvPixelStride;
                    int U = uPtr[uvIdx] - 128;
                    int V = vPtr[uvIdx] - 128;
                    int r = std::max(0, std::min(255, Y + ((1436 * V) >> 10)));
                    int g = std::max(0, std::min(255, Y - ((352 * U + 731 * V) >> 10)));
                    int b = std::max(0, std::min(255, Y + ((1815 * U) >> 10)));
                    int idx = rowIdx + x;
                    dstR[idx] = r * inv255;
                    dstG[idx] = g * inv255;
                    dstB[idx] = b * inv255;
                }
            }
            input->unMap();
            mnnOuts = gModule->onForward({input});
            outPtr = mnnOuts[0]->readMap<float>();
        }

        float minVal = 1e9f, maxVal = -1e9f;
        for (int i = 0; i < planeSize; ++i) {
            float v = outPtr[i];
            if (!std::isnan(v) && !std::isinf(v)) {
                if (v < minVal) minVal = v;
                if (v > maxVal) maxVal = v;
            }
        }
        float invSpan = 255.0f / std::max(1e-5f, maxVal - minVal);

        float centerSum = 0.0f;
        int centerCnt = 0;
        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                float v = outPtr[(cy + dy) * W + (cx + dx)];
                if (!std::isnan(v) && !std::isinf(v) && v > 1e-4f) {
                    centerSum += v;
                    centerCnt++;
                }
            }
        }
        float centerInv = (centerCnt > 0) ? (centerSum / centerCnt) : 0.0f;
        if (centerInv > 1e-4f) {
            centerDistM = normFocal / centerInv;
        }

        void* pixels = nullptr;
        if (AndroidBitmap_lockPixels(env, outBitmap, &pixels) == ANDROID_BITMAP_RESULT_SUCCESS) {
            uint32_t* rgba = static_cast<uint32_t*>(pixels);
            for (int i = 0; i < planeSize; ++i) {
                int idx = static_cast<int>((outPtr[i] - minVal) * invSpan);
                idx = (idx < 0) ? 0 : (idx > 255 ? 255 : idx);
                rgba[i] = gColorLut[idx];
            }
            drawCrosshair(rgba, W, H, cx, cy);
            AndroidBitmap_unlockPixels(env, outBitmap);
        }

        if (!gUseQnn) {
            mnnOuts[0]->unMap();
            if (!gCacheSaved) {
                gRtmgr->updateCache();
                gCacheSaved = true;
            }
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double fps = 1000.0 / ms;

    const char* srcStr = env->GetStringUTFChars(jFocalSource, nullptr);
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1)
        << (gUseQnn ? "QNN-HTP W8A16 | " : "OpenCL-BUF FP32 | ")
        << ms << " ms (" << fps << " FPS)\n"
        << std::setprecision(2)
        << "Center Dist: " << centerDistM << " m\n"
        << std::setprecision(3)
        << "f_norm: " << normFocal << " (" << srcStr << ")";
    env->ReleaseStringUTFChars(jFocalSource, srcStr);

    return env->NewStringUTF(oss.str().c_str());
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_depthpro2android_MainActivity_releaseModel(
        JNIEnv* /* env */,
        jobject /* this */) {
    std::lock_guard<std::mutex> lock(gMutex);
    gQnn.reset();
    gModule.reset();
    gRtmgr.reset();
}