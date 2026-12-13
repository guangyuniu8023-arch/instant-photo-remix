---
name: instant-photo-remix
description: 用包内 CPU 深度模型和固定脚本把 1 至 4 张原照做成立体拍立得四连拍 MP4。用于拍立得吐片、翻转叠放、相纸左右回摆、照片内部远近视差，以及在本技能引导下附图发送“素材 1”。不调用生图或视频模型。
---

# 立体拍立得 · 离线深度版

只收原照，运行一次包内脚本。**不要调用生图、视频生成或抠图工具，不索取或另做深度图，不联网下载、安装依赖或临时写代码。** 只问用法或安装时不执行。

1. 按用户指定顺序取 1 至 4 张原照。没有照片时请用户发图；超过四张且未指定时，询问使用哪四张。少于四张时由脚本循环取用，不要重复传图。
2. 端内用 `sandbox_upload_files` 投放原照、`sandbox_upload_skills` 投放完整技能包。只使用返回的工作区相对路径，不把素材代号、网址或宿主机绝对路径当作文件路径。
3. 用 `sandbox_exec_command` 在工作区根目录执行，`cwd` 为 `.`。本地从技能包外运行。替换示例包路径、尚不存在的包外输出目录和照片路径，JSON 作为单个参数传入：

```sh
python3 'instant-photo-remix/scripts/render.py' --out 'instant_run_01' --config-json '{"photos":["work/1.jpg","work/2.jpg","work/3.jpg","work/4.jpg"]}'
```

4. 只在退出码为零且 `status` 为 `success` 时验收。用 `sandbox_download_files` 私下查看 `qa.depth_alignment_relative_path` 和 `qa.keyframes_relative_path`，只传 `file_paths`，省略 `publish_file_paths`。本地直接查看。对齐图每行依次是原照、白近黑远的深度图、原照叠加红色深度边缘。确认近处深色物体不会因颜色变远，检查头发、手脚和遮挡边缘。检查正反摆时白边不露底、主体不撕裂、前后景有相对运动。
5. 验收通过后只交付 `artifact.relative_path` 对应的 MP4。端内将它同时填入 `sandbox_download_files` 的 `file_paths` 和 `publish_file_paths`，等待成功再告知用户。不要公开原照、深度图或质检图。

若路径或取景不对，改正一次；若有轻微重影，可用新目录将 `strength` 调至 `0.55` 重跑一次。模型缺失、推理不可用或仍不合格时说明原因并停止，不能改用分割或生图兜底。

## 可选参数

- `fps` 默认 `60`，CPU 时间紧张可用 `30`。`strength` 默认 `0.85`，范围 `0` 至 `1.2`，设为 `0` 时只转相纸。
- 画窗为 3:4，默认居中裁切。主体偏离中心才传 `subjects`，与 `photos` 等长，每项为 `null` 或 `[左,上,右,下]`，用校正方向后整图的 0–1 坐标，框宽高至少为 0.08。由你看图填写，不让用户量坐标。
