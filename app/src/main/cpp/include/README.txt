Place the Qualcomm QNN SDK header directory (`QNN/`) in this folder before building.

Source path in QNN SDK:
  <QNN_SDK_ROOT>/include/QNN/

Expected structure:
  app/src/main/cpp/include/QNN/
  ├── QnnBackend.h
  ├── QnnCommon.h
  ├── QnnContext.h
  ├── HTP/
  ├── System/
  └── ...

---
编译前请将高通 QNN SDK 中的 `QNN/` 头文件目录完整复制到当前文件夹下。
（受高通 SDK 许可协议限制，本仓库不直接分发 QNN 头文件，请从 Qualcomm 官网自行下载。）