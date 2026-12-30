# VSR 1.4.0 Windows CUDA 12.8 R2 ONNX 便携构建

基于上游提交 `66241f64c1be5ea6673bb33d10862324258e97ad`（2026-12-04）。
Python 3.12.10、PyTorch 2.7.1+cu128、torchvision 0.22.1+cu128、ONNX 和 ONNX Runtime GPU。
Paddle CPU 3.2.2 保留作原始模型参考与兼容路径；精确依赖版本见 requirements-lock.txt。

## 使用

1. 将整个 7z 包解压到本地可写目录，保留全部文件。
2. 安装支持自己显卡和 CUDA 12.8 的 NVIDIA 驱动。无需安装 Python、CUDA Toolkit 或 cuDNN。
3. 双击 `Check-GPU.cmd`，确认 `cuda_available: true` 和 `gpu_execution_test: passed`。
4. 双击 `VSR-GPU.exe` 启动界面。`Start-GPU.cmd` 可查看控制台。
5. 在高级设置中启用硬件加速，先使用默认 STTN 模式和短视频确认效果。

命令行：`CLI.cmd -i C:\Videos\input.mp4 -o C:\Videos\output.mp4 --inpaint-mode sttn-auto`。
建议使用绝对路径，避免覆盖原视频。启动日志：`VSR-GPU.log`。
GPU 检测窗口会保留结果，详细结果见 `gpu-diagnostic.json`。
请解压到独立新目录，避免与旧包依赖混用。

## GPU 范围与验证边界

| 显卡 | 计算能力 | 兼容方式 |
| --- | --- | --- |
| RTX 20 系 | 7.5 | sm_75 |
| RTX 30 系 | 8.6 | sm_86 |
| RTX 40 系 | 8.9 | 同一主架构下向前兼容的 cubin，以诊断输出为准 |
| RTX 50 系 | 12.0 | sm_120，Blackwell 原生内核 |

工作流检查架构标志、全部模型权重、依赖导入、GUI 初始化、LaMa CPU 推理、两套 ONNX 字幕检测与完整短视频处理。
ONNX 检测结果还会与原 Paddle 模型对比，验证转换没有改变字幕定位。
GitHub 托管 Windows Runner 没有 NVIDIA GPU，构建成功不代表已完成四代显卡的实机测试。
`Check-GPU.cmd` 在目标显卡上执行 CUDA 卷积、torchvision 变形卷积、FFT 和两套字幕检测模型，
并检查 ONNX 逐节点 profiling 中确实存在 CUDA 执行记录，结果写入 `gpu-diagnostic.json`。
完整模型和视频效果仍需在目标显卡上实测。显存不足时降低批量帧数或分辨率。

STTN、LaMa、ProPainter 的神经网络修复使用 PyTorch CUDA。
精准/快速字幕检测均使用预转换的 PP-OCRv5 ONNX 模型；硬件加速启用且 CUDA 可用时运行于 CUDAExecutionProvider。
关闭硬件加速或没有 CUDA 设备时，字幕检测运行于 ONNX Runtime CPU。启动日志会显示实际后端。
GPU 初始化失败会报告错误，避免静默回落 CPU 并仍显示为 GPU。
视频编码沿用上游 FFmpeg/libx264。此包不宣称全流程均在 GPU 上执行。

## 构建差异与记录

- 使用便携 Python 和完整依赖，避免 QPT 首次运行联网安装。
- R2 补齐 ONNX/ONNX Runtime GPU，直接运行 ONNX 检测，避免误启用需要额外 UltraInfer 的 HPI。
- 将转换工具放在独立构建环境，避免 Windows 下 Paddle2ONNX 与 Paddle 的 DLL 版本冲突。
- PyTorch 从 2.7.0 更新到同系列修复版 2.7.1，锁定 CUDA 12.8 wheel。
- 修正 `ModelConfig` 中 `bit-lama.pt` 拼写，确保预合并模型被识别。
- 预合并上游自带模型和 Windows FFmpeg，未更换模型。
- 默认关闭启动更新检查，避免通用 CPU Release 覆盖 GPU 包，可在设置手动恢复。
- 附带 Microsoft VC++ 运行库 DLL，软件和第三方依赖保留各自许可证。

`build-info.json` 记录源码版本，`requirements-lock.txt` 和 `dependency-install-report.json` 记录实际依赖。
`onnx-export.json` 记录预转换模型校验值；`ocr-validation.json`、`validation-*.json` 记录构建时功能检查。
压缩包旁的 `SHA256SUMS.txt` 用于校验完整性。请勿仅复制 EXE。

参考：
- https://github.com/YaoFANGUK/video-subtitle-remover
- https://pytorch.org/get-started/previous-versions/
- https://developer.nvidia.com/cuda-gpus
- https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html
- https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist
- https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html
