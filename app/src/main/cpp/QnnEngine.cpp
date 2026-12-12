#include "QnnEngine.hpp"
#include <dlfcn.h>
#include <cstdlib>
#include <fstream>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <android/log.h>

#include "QNN/QnnInterface.h"
#include "QNN/System/QnnSystemInterface.h"
#include "QNN/HTP/QnnHtpDevice.h"
#include "QNN/HTP/QnnHtpPerfInfrastructure.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "QnnEngine", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "QnnEngine", __VA_ARGS__)

struct QnnEngine::Impl {
    void* htpLib = nullptr;
    void* sysLib = nullptr;
    QNN_INTERFACE_VER_TYPE qnn = {};
    QNN_SYSTEM_INTERFACE_VER_TYPE qnnSys = {};

    Qnn_BackendHandle_t backend = nullptr;
    Qnn_DeviceHandle_t device = nullptr;
    Qnn_ContextHandle_t context = nullptr;
    Qnn_GraphHandle_t graph = nullptr;

    // HTP 功耗控制句柄
    QnnHtpDevice_PerfInfrastructure_t perfInfra = {};
    uint32_t powerConfigId = 0;
    bool hasPowerConfig = false;

    Qnn_Tensor_t inputTensor = QNN_TENSOR_INIT;
    Qnn_Tensor_t outputTensor = QNN_TENSOR_INIT;
    std::vector<uint32_t> inDims;
    std::vector<uint32_t> outDims;
    std::string inName;
    std::string outName;
    std::string graphName;

    // 预分配量化缓冲区与查表
    std::vector<uint8_t> quantInBuf;
    std::vector<uint8_t> quantOutBuf;
    uint16_t inLut16[256] = {};
    bool u16FastPath = false;
    float outScale = 1.0f;
    int32_t outOffset = 0;
};

static Qnn_DataType_t getTensorDataType(const Qnn_Tensor_t& t) {
    return (t.version == QNN_TENSOR_VERSION_1) ? t.v1.dataType : t.v2.dataType;
}

static Qnn_QuantizeParams_t getTensorQuantParams(const Qnn_Tensor_t& t) {
    return (t.version == QNN_TENSOR_VERSION_1) ? t.v1.quantizeParams : t.v2.quantizeParams;
}

static size_t calcElementCount(const std::vector<uint32_t>& dims) {
    if (dims.empty()) return 0;
    size_t n = 1;
    for (uint32_t d : dims) n *= d;
    return n;
}

static void copyTensorMeta(const Qnn_Tensor_t& src, Qnn_Tensor_t& dst,
                           std::string& nameBuf, std::vector<uint32_t>& dimsBuf) {
    dst = src;
    if (src.version == QNN_TENSOR_VERSION_1) {
        nameBuf = src.v1.name ? src.v1.name : "";
        dimsBuf.assign(src.v1.dimensions, src.v1.dimensions + src.v1.rank);
        dst.v1.name = nameBuf.c_str();
        dst.v1.dimensions = dimsBuf.data();
        dst.v1.memType = QNN_TENSORMEMTYPE_RAW;
    } else if (src.version == QNN_TENSOR_VERSION_2) {
        nameBuf = src.v2.name ? src.v2.name : "";
        dimsBuf.assign(src.v2.dimensions, src.v2.dimensions + src.v2.rank);
        dst.v2.name = nameBuf.c_str();
        dst.v2.dimensions = dimsBuf.data();
        dst.v2.memType = QNN_TENSORMEMTYPE_RAW;
    }
}

QnnEngine::~QnnEngine() { release(); }

bool QnnEngine::init(const std::string& modelPath, const std::string& nativeLibDir) {
    release();
    impl_ = new Impl();

    std::string adspPath = nativeLibDir + ";/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp";
    setenv("ADSP_LIBRARY_PATH", adspPath.c_str(), 1);

    impl_->htpLib = dlopen("libQnnHtp.so", RTLD_NOW | RTLD_LOCAL);
    impl_->sysLib = dlopen("libQnnSystem.so", RTLD_NOW | RTLD_LOCAL);
    if (!impl_->htpLib || !impl_->sysLib) {
        LOGE("dlopen failed: %s", dlerror());
        release();
        return false;
    }

    auto getProviders = (decltype(&QnnInterface_getProviders))dlsym(impl_->htpLib, "QnnInterface_getProviders");
    auto getSysProviders = (decltype(&QnnSystemInterface_getProviders))dlsym(impl_->sysLib, "QnnSystemInterface_getProviders");
    if (!getProviders || !getSysProviders) {
        LOGE("dlsym getProviders failed");
        release();
        return false;
    }

    const QnnInterface_t** providers = nullptr;
    uint32_t numProviders = 0;
    if (getProviders(&providers, &numProviders) != QNN_SUCCESS || numProviders == 0) {
        LOGE("QnnInterface_getProviders failed");
        release();
        return false;
    }
    impl_->qnn = providers[0]->QNN_INTERFACE_VER_NAME;

    const QnnSystemInterface_t** sysProviders = nullptr;
    uint32_t numSysProviders = 0;
    if (getSysProviders(&sysProviders, &numSysProviders) != QNN_SUCCESS || numSysProviders == 0) {
        LOGE("QnnSystemInterface_getProviders failed");
        release();
        return false;
    }
    impl_->qnnSys = sysProviders[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    std::ifstream file(modelPath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        LOGE("Cannot open model file: %s", modelPath.c_str());
        release();
        return false;
    }
    size_t binSize = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios::beg);
    std::vector<uint8_t> binBuf(binSize);
    file.read(reinterpret_cast<char*>(binBuf.data()), binSize);

    QnnSystemContext_Handle_t sysCtx = nullptr;
    if (impl_->qnnSys.systemContextCreate(&sysCtx) != QNN_SUCCESS) {
        LOGE("systemContextCreate failed");
        release();
        return false;
    }
    const QnnSystemContext_BinaryInfo_t* binInfo = nullptr;
    Qnn_ContextBinarySize_t binInfoSize = 0;
    if (impl_->qnnSys.systemContextGetBinaryInfo(sysCtx, binBuf.data(), binSize, &binInfo, &binInfoSize) != QNN_SUCCESS) {
        LOGE("systemContextGetBinaryInfo failed");
        impl_->qnnSys.systemContextFree(sysCtx);
        release();
        return false;
    }

    const QnnSystemContext_GraphInfo_t* gInfo = nullptr;
    if (binInfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
        gInfo = &binInfo->contextBinaryInfoV1.graphs[0];
    } else if (binInfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        gInfo = &binInfo->contextBinaryInfoV2.graphs[0];
    } else if (binInfo->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) {
        gInfo = &binInfo->contextBinaryInfoV3.graphs[0];
    }

    if (!gInfo) {
        LOGE("Unsupported binaryInfo version");
        impl_->qnnSys.systemContextFree(sysCtx);
        release();
        return false;
    }

    if (gInfo->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
        impl_->graphName = gInfo->graphInfoV1.graphName;
        copyTensorMeta(gInfo->graphInfoV1.graphInputs[0], impl_->inputTensor, impl_->inName, impl_->inDims);
        copyTensorMeta(gInfo->graphInfoV1.graphOutputs[0], impl_->outputTensor, impl_->outName, impl_->outDims);
    } else if (gInfo->version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
        impl_->graphName = gInfo->graphInfoV3.graphName;
        copyTensorMeta(gInfo->graphInfoV3.graphInputs[0], impl_->inputTensor, impl_->inName, impl_->inDims);
        copyTensorMeta(gInfo->graphInfoV3.graphOutputs[0], impl_->outputTensor, impl_->outName, impl_->outDims);
    }
    impl_->qnnSys.systemContextFree(sysCtx);

    // 预计算输入量化 LUT & 预分配 U16 缓冲
    auto inType = getTensorDataType(impl_->inputTensor);
    auto outType = getTensorDataType(impl_->outputTensor);
    auto inQ = getTensorQuantParams(impl_->inputTensor);
    auto outQ = getTensorQuantParams(impl_->outputTensor);
    impl_->outScale = outQ.scaleOffsetEncoding.scale;
    impl_->outOffset = outQ.scaleOffsetEncoding.offset;

    if (inType == QNN_DATATYPE_UFIXED_POINT_16 && outType == QNN_DATATYPE_UFIXED_POINT_16) {
        float invScale = 1.0f / inQ.scaleOffsetEncoding.scale;
        int32_t offset = inQ.scaleOffsetEncoding.offset;
        for (int v = 0; v < 256; ++v) {
            float f = v * (1.0f / 255.0f);
            int32_t q = static_cast<int32_t>(std::lround(f * invScale)) - offset;
            impl_->inLut16[v] = static_cast<uint16_t>(std::max(0, std::min(65535, q)));
        }
        size_t inCount = calcElementCount(impl_->inDims);
        size_t outCount = calcElementCount(impl_->outDims);
        impl_->quantInBuf.resize(inCount * sizeof(uint16_t));
        impl_->quantOutBuf.resize(outCount * sizeof(uint16_t));
        impl_->u16FastPath = true;

        // 提前绑定固定缓冲区指针
        if (impl_->inputTensor.version == QNN_TENSOR_VERSION_1) {
            impl_->inputTensor.v1.clientBuf = { impl_->quantInBuf.data(), static_cast<uint32_t>(impl_->quantInBuf.size()) };
        } else {
            impl_->inputTensor.v2.clientBuf = { impl_->quantInBuf.data(), static_cast<uint32_t>(impl_->quantInBuf.size()) };
        }
        if (impl_->outputTensor.version == QNN_TENSOR_VERSION_1) {
            impl_->outputTensor.v1.clientBuf = { impl_->quantOutBuf.data(), static_cast<uint32_t>(impl_->quantOutBuf.size()) };
        } else {
            impl_->outputTensor.v2.clientBuf = { impl_->quantOutBuf.data(), static_cast<uint32_t>(impl_->quantOutBuf.size()) };
        }
    }

    if (impl_->qnn.backendCreate(nullptr, nullptr, &impl_->backend) != QNN_SUCCESS) {
        LOGE("backendCreate failed");
        release();
        return false;
    }
    if (impl_->qnn.deviceCreate && impl_->qnn.deviceCreate(nullptr, nullptr, &impl_->device) != QNN_SUCCESS) {
        LOGE("deviceCreate failed");
        release();
        return false;
    }

    // 开启 HTP 满血性能模式 (DCVS v3 BURST / MAX_VOLTAGE_CORNER)
    if (impl_->qnn.deviceGetInfrastructure) {
        QnnDevice_Infrastructure_t deviceInfra = nullptr;
        if (impl_->qnn.deviceGetInfrastructure(&deviceInfra) == QNN_SUCCESS && deviceInfra != nullptr) {
            auto* htpInfra = static_cast<QnnHtpDevice_Infrastructure_t*>(deviceInfra);
            if (htpInfra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
                impl_->perfInfra = htpInfra->perfInfra;
                if (impl_->perfInfra.createPowerConfigId &&
                    impl_->perfInfra.createPowerConfigId(0, 0, &impl_->powerConfigId) == QNN_SUCCESS) {
                    impl_->hasPowerConfig = true;
                    QnnHtpPerfInfrastructure_PowerConfig_t dcvsCfg = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    dcvsCfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
                    dcvsCfg.dcvsV3Config.contextId = impl_->powerConfigId;
                    dcvsCfg.dcvsV3Config.setDcvsEnable = 1;
                    dcvsCfg.dcvsV3Config.dcvsEnable = 0; // 关闭动态降频
                    dcvsCfg.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
                    dcvsCfg.dcvsV3Config.setSleepLatency = 1;
                    dcvsCfg.dcvsV3Config.sleepLatency = 40;
                    dcvsCfg.dcvsV3Config.setSleepDisable = 1;
                    dcvsCfg.dcvsV3Config.sleepDisable = 1;
                    dcvsCfg.dcvsV3Config.setBusParams = 1;
                    dcvsCfg.dcvsV3Config.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvsCfg.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvsCfg.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvsCfg.dcvsV3Config.setCoreParams = 1;
                    dcvsCfg.dcvsV3Config.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvsCfg.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;
                    dcvsCfg.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_MAX_VOLTAGE_CORNER;

                    const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = { &dcvsCfg, nullptr };
                    auto pStatus = impl_->perfInfra.setPowerConfig(impl_->powerConfigId, cfgs);
                    LOGI("HTP BURST power config set, status=%u", static_cast<uint32_t>(pStatus));
                }
            }
        }
    }

    if (impl_->qnn.contextCreateFromBinary(impl_->backend, impl_->device, nullptr,
                                           binBuf.data(), binSize, &impl_->context, nullptr) != QNN_SUCCESS) {
        LOGE("contextCreateFromBinary failed");
        release();
        return false;
    }
    if (impl_->qnn.graphRetrieve(impl_->context, impl_->graphName.c_str(), &impl_->graph) != QNN_SUCCESS) {
        LOGE("graphRetrieve failed for %s", impl_->graphName.c_str());
        release();
        return false;
    }

    LOGI("QNN HTP init success! Graph: %s | U16FastPath=%d", impl_->graphName.c_str(), impl_->u16FastPath);
    return true;
}

bool QnnEngine::isU16FastPath() const { return impl_ && impl_->u16FastPath; }
uint16_t* QnnEngine::getInputBufferU16() { return impl_ ? reinterpret_cast<uint16_t*>(impl_->quantInBuf.data()) : nullptr; }
const uint16_t* QnnEngine::getOutputBufferU16() const { return impl_ ? reinterpret_cast<const uint16_t*>(impl_->quantOutBuf.data()) : nullptr; }
const uint16_t* QnnEngine::getInputLutU16() const { return impl_ ? impl_->inLut16 : nullptr; }
float QnnEngine::getOutputScale() const { return impl_ ? impl_->outScale : 1.0f; }
int32_t QnnEngine::getOutputOffset() const { return impl_ ? impl_->outOffset : 0; }

bool QnnEngine::inferPrepared() {
    if (!impl_ || !impl_->graph || !impl_->u16FastPath) return false;
    auto status = impl_->qnn.graphExecute(impl_->graph, &impl_->inputTensor, 1,
                                          &impl_->outputTensor, 1, nullptr, nullptr);
    return status == QNN_SUCCESS;
}

bool QnnEngine::infer(const float* inputNHWC, size_t inputBytes, float* outputDepth, size_t outputBytes) {
    if (!impl_ || !impl_->graph) return false;

    const size_t inCount = inputBytes / sizeof(float);
    const size_t outCount = outputBytes / sizeof(float);

    void* inDataPtr = const_cast<float*>(inputNHWC);
    uint32_t inDataBytes = static_cast<uint32_t>(inputBytes);
    auto inType = getTensorDataType(impl_->inputTensor);
    auto inQ = getTensorQuantParams(impl_->inputTensor);

    if (inType == QNN_DATATYPE_UFIXED_POINT_16) {
        impl_->quantInBuf.resize(inCount * sizeof(uint16_t));
        auto* dst = reinterpret_cast<uint16_t*>(impl_->quantInBuf.data());
        float invScale = 1.0f / inQ.scaleOffsetEncoding.scale;
        int32_t offset = inQ.scaleOffsetEncoding.offset;
        for (size_t i = 0; i < inCount; ++i) {
            int32_t q = static_cast<int32_t>(std::lround(inputNHWC[i] * invScale)) - offset;
            dst[i] = static_cast<uint16_t>(std::max(0, std::min(65535, q)));
        }
        inDataPtr = impl_->quantInBuf.data();
        inDataBytes = static_cast<uint32_t>(impl_->quantInBuf.size());
    } else if (inType == QNN_DATATYPE_UFIXED_POINT_8) {
        impl_->quantInBuf.resize(inCount * sizeof(uint8_t));
        auto* dst = impl_->quantInBuf.data();
        float invScale = 1.0f / inQ.scaleOffsetEncoding.scale;
        int32_t offset = inQ.scaleOffsetEncoding.offset;
        for (size_t i = 0; i < inCount; ++i) {
            int32_t q = static_cast<int32_t>(std::lround(inputNHWC[i] * invScale)) - offset;
            dst[i] = static_cast<uint8_t>(std::max(0, std::min(255, q)));
        }
        inDataPtr = impl_->quantInBuf.data();
        inDataBytes = static_cast<uint32_t>(impl_->quantInBuf.size());
    }

    void* outDataPtr = outputDepth;
    uint32_t outDataBytes = static_cast<uint32_t>(outputBytes);
    auto outType = getTensorDataType(impl_->outputTensor);
    auto outQ = getTensorQuantParams(impl_->outputTensor);

    if (outType == QNN_DATATYPE_UFIXED_POINT_16) {
        impl_->quantOutBuf.resize(outCount * sizeof(uint16_t));
        outDataPtr = impl_->quantOutBuf.data();
        outDataBytes = static_cast<uint32_t>(impl_->quantOutBuf.size());
    } else if (outType == QNN_DATATYPE_UFIXED_POINT_8) {
        impl_->quantOutBuf.resize(outCount * sizeof(uint8_t));
        outDataPtr = impl_->quantOutBuf.data();
        outDataBytes = static_cast<uint32_t>(impl_->quantOutBuf.size());
    }

    if (impl_->inputTensor.version == QNN_TENSOR_VERSION_1) {
        impl_->inputTensor.v1.clientBuf = { inDataPtr, inDataBytes };
    } else {
        impl_->inputTensor.v2.clientBuf = { inDataPtr, inDataBytes };
    }
    if (impl_->outputTensor.version == QNN_TENSOR_VERSION_1) {
        impl_->outputTensor.v1.clientBuf = { outDataPtr, outDataBytes };
    } else {
        impl_->outputTensor.v2.clientBuf = { outDataPtr, outDataBytes };
    }

    auto status = impl_->qnn.graphExecute(impl_->graph, &impl_->inputTensor, 1,
                                          &impl_->outputTensor, 1, nullptr, nullptr);
    if (status != QNN_SUCCESS) return false;

    if (outType == QNN_DATATYPE_UFIXED_POINT_16) {
        const auto* src = reinterpret_cast<const uint16_t*>(impl_->quantOutBuf.data());
        float scale = outQ.scaleOffsetEncoding.scale;
        int32_t offset = outQ.scaleOffsetEncoding.offset;
        for (size_t i = 0; i < outCount; ++i) {
            outputDepth[i] = (static_cast<int32_t>(src[i]) + offset) * scale;
        }
    } else if (outType == QNN_DATATYPE_UFIXED_POINT_8) {
        const auto* src = impl_->quantOutBuf.data();
        float scale = outQ.scaleOffsetEncoding.scale;
        int32_t offset = outQ.scaleOffsetEncoding.offset;
        for (size_t i = 0; i < outCount; ++i) {
            outputDepth[i] = (static_cast<int32_t>(src[i]) + offset) * scale;
        }
    }
    return true;
}

void QnnEngine::release() {
    if (!impl_) return;
    if (impl_->hasPowerConfig && impl_->perfInfra.destroyPowerConfigId) {
        impl_->perfInfra.destroyPowerConfigId(impl_->powerConfigId);
    }
    if (impl_->context && impl_->qnn.contextFree) impl_->qnn.contextFree(impl_->context, nullptr);
    if (impl_->device && impl_->qnn.deviceFree) impl_->qnn.deviceFree(impl_->device);
    if (impl_->backend && impl_->qnn.backendFree) impl_->qnn.backendFree(impl_->backend);
    if (impl_->htpLib) dlclose(impl_->htpLib);
    if (impl_->sysLib) dlclose(impl_->sysLib);
    delete impl_;
    impl_ = nullptr;
}