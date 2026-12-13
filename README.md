# 立体拍立得 · 离线深度版

输入 1 至 4 张原照，一条命令输出约 9.68 秒、720 × 1440 的 H.264 / AAC 拍立得四连拍。单图会在四张相纸上以略有差异的取景复用，不生成新动作。相机吐片后，相纸翻正、左右回摆并错开叠放，照片内部前后景随角度产生视差。

**包内直接计算深度，不再调用生图或视频模型。** 不用 GPU，不联网，不在运行时下载模型或安装依赖。原照仅在当前工作区处理。导入整个 `instant-photo-remix` 文件夹，端内调用见 [SKILL.md](SKILL.md)。

## 运行

需要 Python 3.10+、NumPy、Pillow 9.1+、OpenCV（建议 4.10+）和有 `libx264` 的 FFmpeg。编码器取自 PATH 或已有的 `imageio_ffmpeg`。有 ONNX Runtime 时使用其 CPU 后端；没有时用 OpenCV DNN（测试过 4.8.1、4.10.0、5.1.0）运行同一个包内模型。两者均不可用时停止，不会静默改为分割。

从包外工作区运行，使用相对路径和新的输出目录。Bash 示例：

```sh
python3 instant-photo-remix/scripts/render.py --out instant_run_01 --config-json '{"photos":["work/1.jpg","work/2.jpg","work/3.jpg","work/4.jpg"]}'
```

- 只传一张时用 `{"photos":["work/1.jpg"]}`。不再传入 `depth_maps`，也不需要生成图片后重新执行。
- `fps` 为 `60`（默认，580 帧）或 `30`（290 帧）。`strength` 为 0–1.2，默认 0.85。可选 `subjects` 调整居中裁切，`outlines` 粗轮廓可辅助上下留边。
- `status: success` 表示编码和解码检查通过。`outputs/final.mp4` 是成片。`work/depth_01.png` 等为对应 3:4 取景的相对深度图，`work/qa_depth.png` 为对齐图，`work/qa_keyframes.png` 为关键帧，均用于私下验收。
- 仅做旧版双层效果对照时可显式指定 `--layers-only`，此模式不运行模型，也没有深度图。

## 实现与素材

`scripts/parallax.py` 先校正方向和取景，将照片送入深度模型。模型每次运行只加载一次，按顺序推理，相同路径和取景复用结果。脚本按白近黑远的相对逆深度划分最多四个遮挡层，保留层内远近变化，以原照作为纹理，延展遮挡处的背景。`scripts/animation.py` 用相纸角度同步控制内景位移、纸面透视和高光。`scripts/render.py` 负责编码与检查。

这是单目估计的 2.5D 效果，不是精确测距或真实三维重建。细碎发丝、透明物体、被挡住的背景可能有误差；出现重影时可以将 `strength` 调至 `0.55`。

- `assets/depth-anything-v2-small.onnx` 来自 [Depth Anything V2 Small](https://github.com/DepthAnything/Depth-Anything-V2) 的 [ONNX Community 导出版本](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx)，按 [Apache-2.0](assets/Depth-Anything-V2-LICENSE.txt) 分发。本包将输入固定为 420 × 560，折叠常量，改写注意力拆分、缩放与共享归一化以兼容 OpenCV；大权重以 FP16 存储，计算用 FP32。原始 `model.onnx` SHA-256：`afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c`。脚本校验的是修改后文件的 SHA-256。
- `assets/camera.mp4` 提供开场 40 帧相机画面和原声音轨，`assets/back.png` 提供相纸背面，均来自本仓库原版参考片。请确认所用照片、素材和音轨的使用权限。
- 代码见 [MIT 许可证](LICENSE)。
