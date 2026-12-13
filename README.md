# 立体拍立得 · 代码版

发 1 至 4 张照片，得到一段约 9.68 秒的竖屏短片。相机连续吐出四张相纸，翻到正面后左右回摆，最后错开叠放。**相纸转动时，照片里的主体和背景也会错开移动。**

[下载代码版 Skill](https://github.com/guangyuniu8023-arch/instant-photo-remix/releases/latest/download/instant-photo-remix.zip) · [查看端内执行流程](SKILL.md)

## 给 Agent 使用

导入这个仓库或安装包，选择「立体拍立得 · 代码版」，发图即可。已经装过旧版的用户请从原仓库更新或重新导入，技能名仍为 `instant-photo-remix`。无需自己写代码。旧版的参考视频换人流程已移除，当前版本不调用生成模型，也不下载深度模型。

- 一张照片会在四张相纸中以略有差别的取景重复出现，不会编造新的动作。想要四个不同瞬间，请按顺序发四张图。
- 照片区域是 3:4，适合主体轮廓清楚、前后景有层次的竖图。横图会裁去部分两侧画面。
- 输出为 720 × 1440、H.264 视频和 AAC 原声。默认 60 fps（580 帧），可切换 30 fps（290 帧）。

## 在本地运行

使用已有 Python 3.10+、NumPy、OpenCV、Pillow 9.1+ 和支持 `libx264` 的 FFmpeg 的环境。编码器优先取系统 PATH，也能使用环境中已有的 `imageio_ffmpeg` 本地二进制。运行过程不需要网络、账号、API 密钥或 GPU。

在包含 `instant-photo-remix/` 和 `photos/` 的工作区中运行，输出目录须为新目录。以下为 Bash 示例：

```sh
python3 instant-photo-remix/scripts/render.py --out instant_run_01 --config-json '{"photos":["photos/1.jpg"]}'
```

```sh
python3 instant-photo-remix/scripts/render.py --out instant_run_02 --config-json '{"photos":["photos/1.jpg","photos/2.jpg","photos/3.jpg","photos/4.jpg"],"fps":30,"strength":0.85}'
```

在输出目录中打开 `outputs/final.mp4`。脚本还会回读成片、核对帧数和画幅，生成 `work/qa_keyframes.png` 供验收。主体偏离中心时可传入归一化的 `subjects` 框；参数格式见 [SKILL.md](SKILL.md)。

## 视差怎么做的

1. `scripts/parallax.py` 用小图上的颜色与轮廓分割（GrabCut）估计近景。它将轮廓、主体位置和画面高度合成相对深度，预填被遮挡的背景。分割不可靠时改用平滑的连续位移。
2. `scripts/animation.py` 用衰减正弦驱动翻正后的回摆，同一个角度控制前后景采样、纸面透视、高光和投影。`strength: 0` 可对照只转相纸的效果。
3. `scripts/render.py` 将画面逐帧送入本地编码器，封装原声并检查输出。包内 `assets/camera.mp4` 只提供开场 40 帧相机画面和完整音轨，`assets/back.png` 提供相纸背面；两者来自本仓库原版参考片。四张正面、吐片、翻转、回摆与叠放由代码合成。

这是单照片的 2.5D 视觉效果，不是真实三维重建或双目空间视频。发丝、透明物体、复杂背景可能出现轻微拉伸；将 `strength` 调至 `0.55` 可减弱。请确认你有权使用所选照片、素材和音轨。

[MIT 许可证](LICENSE)
