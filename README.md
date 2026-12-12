# DepthPro2Android

基于 **Qualcomm QNN (Hexagon NPU)** 与 **Alibaba MNN (OpenCL GPU)** 的 **DepthPro-v2** 安卓端实时单目度量深度估计（Metric Depth Estimation）部署工程。

本项目实现了在 **480×640** 统一分辨率下的双引擎同屏对比与**无感热切换**（无需重启 Camera2 会话），在骁龙 Hexagon v73 NPU 上通过 W8A16 量化与端到端整数化前后处理，达到 **14.4 FPS（~69.7 ms）**，相比同分辨率 OpenCL FP32 推理加速 **6.2 倍**，且近景与中远景测距精度基本对齐。

---

## ✨ 核心特性

- **双引擎无缝热切换**：点击左上角状态栏即可在 **QNN-HTP (W8A16)** 与 **MNN-OpenCL (FP32)** 之间实时切换，Camera2 预览不黑屏、不重启。
- **真实物理测距**：自动读取 Camera2 相机内参（`LENS_INTRINSIC_CALIBRATION`）或物理焦距/传感器尺寸计算归一化焦距 $f_{\text{norm}}$，实时解算中心准星（5×5 区域均值）的物理距离（米）。
- **端到端整数化极速通路（U16 Fast Path）**：
  - 前处理：`YUV420_888 → uint16` 查表直写，跳过浮点归一化与量化开销。
  - 后处理：直接在 `uint16` 空间求全局最值并整数查表映射 Google **Turbo** 伪彩色，仅对中心测距区域做一次反量化。
- **近景 PTQ 量化防截断**：通过混合公开数据集与手机实拍近景工位图（115 张）构建校准集，彻底解决逆深度模型在 W8A16 量化下近景撞顶发红（Clipping）的问题。

---

## 📊 实机性能与效果对比

测试环境：Qualcomm Snapdragon（Hexagon v73 NPU），输入分辨率统一为 **480×640**（横屏左右分屏实时渲染）。

| 推理引擎 | 硬件后端 | 精度 | 单帧耗时（含前后处理） | 帧率 (FPS) | 中心测距 | 加速比 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MNN** | Adreno GPU (OpenCL) | FP32 | ~431.7 ms | 2.3 FPS | 0.43 m | 1.0× |
| **QNN** | **Hexagon v73 NPU (HTP)** | **W8A16** | **~69.7 ms** | **14.4 FPS** | **0.43 m** | **6.2×** |

### 同场景精度对比（480×640）

| MNN OpenCL FP32 (2.3 FPS) | QNN HTP W8A16 (14.4 FPS) |
| :---: | :---: |
| ![MNN Test](docs/mnn_test.jpg) | ![QNN Test](docs/qnn_test.jpg) |

### 实机演示视频（QNN HTP 480×640）

| 室内场景演示 | 室外场景演示 |
| :---: | :---: |
| https://github.com/user-attachments/assets/99e429c1-f537-4fc5-afe9-606509a145e0 | https://github.com/user-attachments/assets/2d34e15e-5d0e-43c0-a0f3-2020d5157479 |

- **室内场景演示**：

https://github.com/user-attachments/assets/99e429c1-f537-4fc5-afe9-606509a145e0

- **室外场景演示**：

https://github.com/user-attachments/assets/2d34e15e-5d0e-43c0-a0f3-2020d5157479

---

## 📁 目录结构

```text
DepthPro2Android/
├── app/
│   └── src/main/
│       ├── cpp/
│       │   ├── include/           # 放置高通 QNN 头文件目录 (QNN/)
│       │   ├── CMakeLists.txt
│       │   ├── native-lib.cpp     # JNI 入口、MNN 推理、YUV/Turbo 前后处理
│       │   ├── QnnEngine.hpp      # QNN HTP 推理封装头文件
│       │   └── QnnEngine.cpp      # QNN Context Binary 加载与 U16 极速通路
│       ├── java/com/example/depthpro2android/
│       │   └── MainActivity.kt    # Camera2 采集、双引擎热切换与 UI 控制
│       └── jniLibs/arm64-v8a/     # 放置高通 QNN Android 运行时 .so
├── scripts/
│   ├── make_calib.py              # QNN 量化校准集生成脚本 (NHWC float32 .raw)
│   ├── htp_config.json            # Hexagon v73 离线编译硬件配置 (VTCM / O3)
│   └── htp_backend_ext.json       # QNN HTP Backend Extensions 入口配置
├── docs/
│   ├── mnn_test.jpg
│   └── qnn_test.jpg
└── README.md
```

## 🛠️ 模型转换流程

以下转换步骤默认在 Linux / WSL2 环境下执行，输入源为导出的 480×640 ONNX 模型（例如 depthpro2-s_480x640_w1.onnx）。

一、MNN 模型转换（FP32）

```Bash
MNNConvert \
  -f ONNX \
  --modelFile onnx_models/depthpro2-s_480x640_w1.onnx \
  --MNNModel mnn_work/depthpro2-s_480x640_w1.mnn \
  --bizCode biz
```

二、QNN 模型转换（HTP v73 W8A16）
1. 准备量化校准集
修改 scripts/make_calib.py 中的数据集路径。建议混合室内、室外及 15–30 cm 手机实拍近景图（本项目采用 65 IBims-1 + 35 Make3D + 15 工位近景图，共 115 张），以撑开逆深度输出层的动态范围：

```Bash
python scripts/make_calib.py
```

2. W8A16 量化与图转换
```Bash
qnn-onnx-converter \
  --input_network onnx_models/depthpro2-s_480x640_w1.onnx \
  --input_list qnn_work/input_list.txt \
  --act_bitwidth 16 \
  --weights_bitwidth 8 \
  --output_path qnn_work/depthpro2_480x640_w8a16.cpp
```

3. 编译宿主机 x86_64 模型库
```Bash
qnn-model-lib-generator \
  -c qnn_work/depthpro2_480x640_w8a16.cpp \
  -b qnn_work/depthpro2_480x640_w8a16.bin \
  -o qnn_work/model_libs \
  -t x86_64-linux-clang
```

4. 离线生成手机端 Context Binary

若目标设备非 Hexagon v73，请先修改 scripts/htp_config.json 中的 dsp_arch 与 soc_model：
```Bash
qnn-context-binary-generator \
  --backend ${QNN_SDK_ROOT}/lib/x86_64-linux-clang/libQnnHtp.so \
  --model qnn_work/model_libs/x86_64-linux-clang/libdepthpro2_480x640_w8a16.so \
  --config_file scripts/htp_backend_ext.json \
  --binary_file depthpro2_480x640_w8a16_v73 \
  --output_dir qnn_work/android_bin
```

## 📱 编译与部署指南
1. 准备第三方 SDK 依赖

本仓库不包含 QNN 头文件与动态库，请从 Qualcomm 官网下载 QNN SDK 2.x 并按以下路径放置：

    QNN 头文件：将 <QNN_SDK_ROOT>/include/QNN/ 复制到 app/src/main/cpp/include/QNN/

    QNN 动态库：将以下 .so 复制到 app/src/main/jniLibs/arm64-v8a/

        <QNN_SDK_ROOT>/lib/aarch64-android/libQnnHtp.so

        <QNN_SDK_ROOT>/lib/aarch64-android/libQnnSystem.so

        <QNN_SDK_ROOT>/lib/aarch64-android/libQnnHtpV73Stub.so

        <QNN_SDK_ROOT>/lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so

    MNN 路径检查：打开 app/src/main/cpp/CMakeLists.txt，将其中本地 MNN 头文件与库路径修改为你本机的实际路径。

2. 编译安装 APK
使用 Android Studio 打开本工程，连接真机并点击 Run 编译安装。

3. 推送模型文件到手机

4. 首次启动 App 创建外部私有目录后，通过 adb push 将转换好的模型推送至手机：
```Bash
adb push depthpro2_480x640_w8a16_v73.bin /sdcard/Android/data/com.example.depthpro2android/files/
adb push depthpro2-s_480x640_w1.mnn /sdcard/Android/data/com.example.depthpro2android/files/
```

重新打开 App 即可默认以 QNN-HTP 启动实时深度估计，点击左上角绿色状态栏可随时热切换至 MNN-OpenCL 进行同屏对比。

## 🙏 致谢

- [Apple ml-depth-pro-2](https://github.com/apple-aiml-research/ml-depth-pro-2)（DepthPro-v2 模型）
- [Alibaba MNN](https://github.com/alibaba/MNN)（OpenCL 推理后端）
- [Qualcomm AI Engine Direct (QNN)](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk)（Hexagon HTP NPU 加速）

## 📄 License

本项目源码采用 MIT License 开源。模型权重与第三方 SDK 请遵循其各自原始许可协议。
