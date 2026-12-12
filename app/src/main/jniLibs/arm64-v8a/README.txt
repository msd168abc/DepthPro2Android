Place the required Qualcomm QNN Android runtime shared libraries (`.so`) in this folder before building.

Required files from QNN SDK:
1. From <QNN_SDK_ROOT>/lib/aarch64-android/:
   - libQnnHtp.so
   - libQnnSystem.so
   - libQnnHtpV73Stub.so   (replace v73 with your target Hexagon DSP arch if different)

2. From <QNN_SDK_ROOT>/lib/hexagon-v73/unsigned/:
   - libQnnHtpV73Skel.so   (match your target Hexagon DSP arch)

---
编译前请将高通 QNN SDK 中对应的 Android 端运行库（`.so`）复制到当前文件夹下。
若目标手机的 Hexagon NPU 架构不是 v73，请替换为对应架构的 Stub 和 Skel 库文件。
（受高通 SDK 许可协议限制，本仓库不直接分发 QNN 动态库，请从 Qualcomm 官网自行下载。）