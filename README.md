# DepthPro2Android

Real-time monocular metric depth estimation (**DepthPro-v2**) on Android, powered by **Qualcomm QNN (Hexagon NPU)** and **Alibaba MNN (OpenCL GPU)**.

This project implements side-by-side real-time rendering and **seamless hot-switching** between QNN and MNN at a unified **480×640** resolution (without restarting the Camera2 session). Powered by W8A16 quantization and an end-to-end integer pre/post-processing pipeline on the Snapdragon Hexagon v73 NPU, it achieves **14.4 FPS (~69.7 ms)**—a **6.2× speedup** over OpenCL FP32 at the same resolution, while maintaining closely aligned metric depth accuracy across both near-field and mid/far-field scenes.

---

## ✨ Key Features

- **Seamless Dual-Engine Hot-Switching**: Tap the top-left status overlay to switch between **QNN-HTP (W8A16)** and **MNN-OpenCL (FP32)** on the fly, without black screens or Camera2 session restarts.
- **Real Metric Distance Estimation**: Automatically extracts normalized focal length $f_{\text{norm}}$ from Camera2 intrinsics (`LENS_INTRINSIC_CALIBRATION`) or physical focal length / sensor size to compute real-world physical distance (in meters) at the center crosshair (5×5 region average).
- **End-to-End Integer Pipeline (U16 Fast Path)**:
  - **Pre-processing**: Direct `YUV420_888 → uint16` LUT mapping, eliminating floating-point normalization and quantization overhead.
  - **Post-processing**: Computes global min/max directly in `uint16` space and maps to the Google **Turbo** colormap via integer LUT; dequantization is performed only once for the center 5×5 distance region.
- **Close-Range PTQ Anti-Clipping**: Calibrated with a diverse 115-image dataset combining public benchmarks and close-range smartphone captures, eliminating near-field inverse-depth saturation/clipping under W8A16 quantization.

---

## 📊 Performance & Visual Comparison

**Test Device**: Qualcomm Snapdragon (Hexagon v73 NPU) | **Input Resolution**: **480×640** (landscape split-screen real-time rendering).

| Engine | Backend | Precision | Latency (End-to-End) | FPS | Center Dist | Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MNN** | Adreno GPU (OpenCL) | FP32 | ~431.7 ms | 2.3 FPS | 0.43 m | 1.0× |
| **QNN** | **Hexagon v73 NPU (HTP)** | **W8A16** | **~69.7 ms** | **14.4 FPS** | **0.43 m** | **6.2×** |

---

## Side-by-Side Accuracy Comparison (480×640)

| MNN OpenCL FP32 (2.3 FPS) | QNN HTP W8A16 (14.4 FPS) |
| :---: | :---: |
| ![MNN Test](docs/mnn_test.jpg) | ![QNN Test](docs/qnn_test.jpg)

---

## On-Device Demo Videos (QNN HTP 480×640)

| Indoor Demo | Outdoor Demo |
| :---: | :---: |
| https://github.com/user-attachments/assets/99e429c1-f537-4fc5-afe9-606509a145e0 | https://github.com/user-attachments/assets/2d34e15e-5d0e-43c0-a0f3-2020d5157479 |

---

## 📁 Project Structure

```text
DepthPro2Android/
├── app/
│   └── src/main/
│       ├── cpp/
│       │   ├── include/           # Place Qualcomm QNN headers here (QNN/)
│       │   ├── CMakeLists.txt
│       │   ├── native-lib.cpp     # JNI entry, MNN inference, YUV/Turbo pre/post-processing
│       │   ├── QnnEngine.hpp      # QNN HTP inference wrapper header
│       │   └── QnnEngine.cpp      # QNN Context Binary loader & U16 Fast Path
│       ├── java/com/example/depthpro2android/
│       │   └── MainActivity.kt    # Camera2 capture, dual-engine hot-switching & UI
│       └── jniLibs/arm64-v8a/     # Place Qualcomm QNN Android runtime .so files here
├── scripts/
│   ├── make_calib.py              # QNN PTQ calibration dataset generator (NHWC float32 .raw)
│   ├── htp_config.json            # Hexagon v73 offline compilation config (VTCM / O3)
│   └── htp_backend_ext.json       # QNN HTP Backend Extensions entry config
├── docs/
│   ├── mnn_test.jpg
│   └── qnn_test.jpg
└── README.md
```

## 🛠️ Model Conversion

The following steps are executed in a Linux / WSL2 environment using an exported 480×640 ONNX model (e.g., depthpro2-s_480x640_w1.onnx).

1.MNN Conversion (FP32)

```Bash
MNNConvert \
  -f ONNX \
  --modelFile onnx_models/depthpro2-s_480x640_w1.onnx \
  --MNNModel mnn_work/depthpro2-s_480x640_w1.mnn \
  --bizCode biz
```

2. QNN Conversion (HTP v73 W8A16)
Step 1: Prepare PTQ Calibration Dataset
Update the dataset paths in scripts/make_calib.py. Mixing indoor, outdoor, and 15–30 cm close-range smartphone shots (this project uses 65 IBims-1 + 35 Make3D + 15 close-range desk photos, 115 images in total) is recommended to preserve the full dynamic range of the inverse-depth output:

```Bash
python scripts/make_calib.py
```

Step 2: W8A16 Quantization & Graph Conversion
```Bash
qnn-onnx-converter \
  --input_network onnx_models/depthpro2-s_480x640_w1.onnx \
  --input_list qnn_work/input_list.txt \
  --act_bitwidth 16 \
  --weights_bitwidth 8 \
  --output_path qnn_work/depthpro2_480x640_w8a16.cpp
```

Step 3: Build Host x86_64 Model Library
```Bash
qnn-model-lib-generator \
  -c qnn_work/depthpro2_480x640_w8a16.cpp \
  -b qnn_work/depthpro2_480x640_w8a16.bin \
  -o qnn_work/model_libs \
  -t x86_64-linux-clang
```

Step 4: Generate On-Device Context Binary (Offline)
If your target device uses a different Hexagon DSP architecture than v73, update dsp_arch and soc_model in scripts/htp_config.json first:
```Bash
qnn-context-binary-generator \
  --backend ${QNN_SDK_ROOT}/lib/x86_64-linux-clang/libQnnHtp.so \
  --model qnn_work/model_libs/x86_64-linux-clang/libdepthpro2_480x640_w8a16.so \
  --config_file scripts/htp_backend_ext.json \
  --binary_file depthpro2_480x640_w8a16_v73 \
  --output_dir qnn_work/android_bin
```

## 📱 Build & Deployment Guide
1. Prepare Third-Party SDK Dependencies

Due to Qualcomm SDK licensing restrictions, QNN headers and shared libraries are not bundled in this repository. Please download Qualcomm QNN SDK 2.x from the Qualcomm Developer Portal and place the files as follows:

    QNN Headers: Copy <QNN_SDK_ROOT>/include/QNN/ to app/src/main/cpp/include/QNN/.
    
    QNN Shared Libraries: Copy the following .so files to app/src/main/jniLibs/arm64-v8a/:
    
       <QNN_SDK_ROOT>/lib/aarch64-android/libQnnHtp.so
       
       <QNN_SDK_ROOT>/lib/aarch64-android/libQnnSystem.so
       
       <QNN_SDK_ROOT>/lib/aarch64-android/libQnnHtpV73Stub.so
       
       <QNN_SDK_ROOT>/lib/hexagon-v73/unsigned/libQnnHtpV73Skel.so
       
   MNN Path Configuration: Open app/src/main/cpp/CMakeLists.txt and update the local MNN include/library paths to match your environment.

3. Build and Install the APK
Open the project in Android Studio, connect your Android device, and click Run to build and install the APK.

4. Push Model Files to the Device
Launch the app once to initialize its external private directory, then push the converted models via adb:
```Bash
adb push depthpro2_480x640_w8a16_v73.bin /sdcard/Android/data/com.example.depthpro2android/files/
adb push depthpro2-s_480x640_w1.mnn /sdcard/Android/data/com.example.depthpro2android/files/
```

Relaunch the app to start real-time depth estimation with QNN-HTP by default. Tap the green status overlay in the top-left corner at any time to hot-switch to MNN-OpenCL for side-by-side comparison.

## 🙏 Acknowledgements

- [Apple ml-depth-pro-2](https://github.com/apple-aiml-research/ml-depth-pro-2)(DepthPro-v2 model)
- [Alibaba MNN](https://github.com/alibaba/MNN)(OpenCL inference backend)
- [Qualcomm AI Engine Direct (QNN)](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk)(Hexagon HTP NPU acceleration)

## 📄 License

The source code of this repository is released under the MIT License. Model weights and third-party SDKs are subject to their respective original licenses.
