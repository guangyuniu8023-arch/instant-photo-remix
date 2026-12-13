import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


WORKSPACE = Path.cwd().resolve()
PACKAGE = Path(__file__).resolve().parents[1]
VIDEO = Path('outputs/final.mp4')
PREVIEW = Path('work/qa_keyframes.png')
ALIGNMENT = Path('work/qa_depth.png')
DEPTH_PROMPT = (
    '将唯一输入照片转换为一张用于视差渲染的灰度相对逆深度图（disparity map）。'
    '保持原图 {width}×{height} 的宽高比、方向、视角、构图和所有轮廓位置。禁止裁切、补边、翻转、变焦、改姿势或增删物体。'
    '亮度只编码到相机的远近：最近处趋白，远景趋黑，中间按距离连续过渡。不要按原图颜色或光照明暗转黑白。'
    '按实际遮挡关系区分前伸的手、手持物、脸、躯干、地面和背景。保留发梢、手指、四肢和空隙的准确边界，'
    '同一表面深度平滑，遮挡交界清晰。不要皮肤纹理、衣服图案、五官描线、阴影、高光、光晕或纯黑白抠图。'
    '仅输出一张不透明中性灰度图，优先 PNG，不加原图、文字、图例、边框或水印。'
)


def local_path(value):
    if not isinstance(value, str) or not value.strip() or ':' in value:
        raise ValueError('请使用工作区内的相对路径。')
    path = Path(value)
    if path.anchor or '..' in path.parts:
        raise ValueError('路径不能是绝对路径或包含上级目录。')
    resolved = (WORKSPACE / path).resolve()
    if not resolved.is_relative_to(WORKSPACE):
        raise ValueError('路径超出工作区。')
    return resolved


def parse_config(text):
    config = json.loads(text)
    if not isinstance(config, dict) or config.keys() - {'photos', 'subjects', 'outlines', 'depth_maps', 'strength', 'fps'}:
        raise ValueError('配置只支持 photos、subjects、outlines、depth_maps、strength 和 fps。')
    photos = config.get('photos')
    if not isinstance(photos, list) or not 1 <= len(photos) <= 4:
        raise ValueError('photos 需要 1 至 4 个图片路径。')
    paths = [local_path(photo) for photo in photos]
    if not all(path.is_file() for path in paths):
        raise ValueError('找不到照片，请核对投放后的相对路径。')
    depth_maps = config.get('depth_maps', [None] * len(paths))
    if not isinstance(depth_maps, list) or len(depth_maps) != len(paths):
        raise ValueError('depth_maps 与 photos 要一一对应。')
    depths = [None if item is None else local_path(item) for item in depth_maps]
    if any(path is not None and not path.is_file() for path in depths):
        raise ValueError('找不到深度图，请核对投放后的相对路径。')
    subjects = config.get('subjects', [None] * len(paths))
    if not isinstance(subjects, list) or len(subjects) != len(paths):
        raise ValueError('subjects 与 photos 要一一对应。')
    for box in subjects:
        if box is None:
            continue
        if not isinstance(box, list) or len(box) != 4 or not all(
                type(value) in (int, float) and 0 <= value <= 1 for value in box):
            raise ValueError('主体框须为 [左, 上, 右, 下]，坐标范围 0 到 1。')
        left, top, right, bottom = box
        if right - left < .08 or bottom - top < .08:
            raise ValueError('主体框宽高均应至少占原图的 8%。')
    outlines = config.get('outlines', [None] * len(paths))
    if not isinstance(outlines, list) or len(outlines) != len(paths):
        raise ValueError('outlines 与 photos 要一一对应。')
    for outline in outlines:
        if outline is None:
            continue
        if not isinstance(outline, list) or not 3 <= len(outline) <= 64:
            raise ValueError('主体轮廓需要 3 至 64 个有序坐标点。')
        for point in outline:
            if not isinstance(point, list) or len(point) != 2 or not all(
                    type(value) in (int, float) and 0 <= value <= 1 for value in point):
                raise ValueError('轮廓点须为 [横坐标, 纵坐标]，坐标范围 0 到 1。')
    fps = config.get('fps', 60)
    strength = config.get('strength', .85)
    if type(fps) is not int or fps not in (30, 60):
        raise ValueError('fps 只能为 30 或 60。')
    if type(strength) not in (int, float) or not 0 <= strength <= 1.2:
        raise ValueError('strength 应为 0 到 1.2 之间的数字。')
    return paths, subjects, outlines, depths, fps, strength


def depth_requests(paths, depths):
    from PIL import Image, ImageOps

    requests = []
    for path in dict.fromkeys(paths):
        indices = [index for index, photo in enumerate(paths) if photo == path]
        supplied = {depths[index] for index in indices if depths[index] is not None}
        if supplied:
            if len(supplied) != 1:
                raise ValueError('同一张原照应复用同一张深度图。')
            depth = supplied.pop()
            if depth in paths or any(other != path and value == depth for other, value in zip(paths, depths)):
                raise ValueError('请分别使用各原照对应的生图结果，不能用原照或其他照片的深度图代替。')
            for index in indices:
                depths[index] = depth
            continue
        with Image.open(path) as image:
            width, height = ImageOps.exif_transpose(image).size
        requests.append({'source': path.relative_to(WORKSPACE).as_posix(),
                         'photo_indices': [index + 1 for index in indices],
                         'width': width, 'height': height,
                         'prompt': DEPTH_PROMPT.format(width=width, height=height)})
    return requests


def encoder():
    executable = shutil.which('ffmpeg')
    if executable:
        return executable
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        return get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        raise RuntimeError('当前环境没有可用的本地 FFmpeg 编码器。') from error


def encode(executable, photos, fps, strength, destination):
    from animation import CAMERA, scene

    command = [executable, '-nostdin', '-loglevel', 'error', '-f', 'rawvideo',
               '-pixel_format', 'bgr24', '-video_size', '720x1440', '-framerate', str(fps),
               '-i', 'pipe:0', '-i', str(CAMERA), '-map', '0:v:0', '-map', '1:a:0',
               '-c:a', 'copy', '-c:v', 'libx264', '-threads', '4', '-preset', 'veryfast',
               '-crf', '16', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(destination)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for frame in scene(photos, fps, strength):
            process.stdin.write(frame)
    if process.returncode:
        raise RuntimeError('本地视频编码失败，请检查 FFmpeg 的 H.264 编码支持。')


def check_video(video, preview, fps):
    import cv2 as cv
    import numpy as np
    from animation import SHOTS, TICKS

    repeat = fps // 30
    ticks = [15, 53, 75, TICKS - 1]
    ticks.extend(shot[2] + delay for delay in (2, 7, 33) for shot in SHOTS)
    samples = [round(tick * repeat) for tick in ticks]
    thumbnails = {}
    capture = cv.VideoCapture(str(video))
    try:
        if not capture.isOpened() or abs(capture.get(cv.CAP_PROP_FPS) - fps) > .01:
            raise RuntimeError('成片无法读取或帧率不符。')
        for index in range(TICKS * repeat):
            if not capture.grab():
                raise RuntimeError(f'成片在第 {index} 帧提前结束。')
            if index in samples:
                success, frame = capture.retrieve()
                if not success or frame.shape != (1440, 720, 3):
                    raise RuntimeError('成片关键帧解码失败或画幅不符。')
                if index in samples[:4]:
                    thumbnails[index] = cv.resize(frame, (320, 640), interpolation=cv.INTER_AREA)
                else:
                    thumbnails[index] = cv.resize(frame[350:950, 120:600], (320, 400), interpolation=cv.INTER_AREA)
        if capture.grab():
            raise RuntimeError('成片超过预定帧数。')
    finally:
        capture.release()
    sheet = np.vstack([np.hstack([thumbnails[index] for index in samples[start:start + 4]])
                       for start in range(0, len(samples), 4)])
    success, encoded = cv.imencode('.png', sheet)
    if not success:
        raise RuntimeError('无法生成质检图。')
    encoded.tofile(preview)
    return TICKS * repeat


def render(args):
    paths, subjects, outlines, depths, fps, strength = parse_config(args.config_json)
    output = local_path(args.out)
    if output.is_relative_to(PACKAGE) or output.exists():
        raise ValueError('请使用技能包以外、尚不存在的本次输出目录。')
    if args.layers_only:
        if any(depths):
            raise ValueError('纯分层模式不能同时提供深度图。')
    else:
        requests = depth_requests(paths, depths)
        if requests:
            return {'status': 'needs_image_generation', 'requests': requests,
                    'next': '由宿主 Agent 逐项调用图生图工具，将所得文件按照片顺序填入 depth_maps 后重跑。'}
    import cv2 as cv
    import numpy as np
    from parallax import PrintPhoto

    cv.setNumThreads(4)
    executable = encoder()
    photos = []
    for index, inputs in enumerate(zip(paths, subjects, outlines, depths), start=1):
        try:
            photos.append(PrintPhoto(*inputs))
        except (ValueError, OSError) as error:
            raise ValueError(f'第 {index} 张：{error}') from error
    relative = output.relative_to(WORKSPACE)
    qa = {'keyframes_relative_path': (relative / PREVIEW).as_posix()}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        run = Path(temporary) / 'run'
        (run / VIDEO).parent.mkdir(parents=True)
        (run / PREVIEW).parent.mkdir()
        if not args.layers_only:
            sheet = np.vstack([photo.depth_preview() for photo in photos])
            success, encoded = cv.imencode('.png', sheet)
            if not success:
                raise RuntimeError('无法生成深度对齐质检图。')
            encoded.tofile(run / ALIGNMENT)
            qa['depth_alignment_relative_path'] = (relative / ALIGNMENT).as_posix()
        encode(executable, photos, fps, strength, run / VIDEO)
        frames = check_video(run / VIDEO, run / PREVIEW, fps)
        run.rename(output)
    return {
        'status': 'success',
        'artifact': {'relative_path': (relative / VIDEO).as_posix(), 'mime_type': 'video/mp4',
                     'width': 720, 'height': 1440, 'fps': fps, 'frames': frames},
        'qa': qa,
    }


def main():
    parser = argparse.ArgumentParser(description='为宿主生成图生图任务，收到深度图后在本地渲染拍立得四连拍。')
    parser.add_argument('--out', required=True)
    parser.add_argument('--config-json', required=True)
    parser.add_argument('--layers-only', action='store_true', help='仅显式选择纯代码双层视差时使用，跳过生图。')
    args = parser.parse_args()
    try:
        report = render(args)
    except Exception as error:
        report = {'status': 'failed', 'error': {'code': type(error).__name__, 'message': str(error)}}
    print(json.dumps(report, ensure_ascii=False))
    return 1 if report['status'] == 'failed' else 0


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.exit(main())
