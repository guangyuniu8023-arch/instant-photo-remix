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
    if not isinstance(config, dict) or config.keys() - {'photos', 'subjects', 'strength', 'fps'}:
        raise ValueError('配置只支持 photos、subjects、strength 和 fps。')
    photos = config.get('photos')
    if not isinstance(photos, list) or not 1 <= len(photos) <= 4:
        raise ValueError('photos 需要 1 至 4 个图片路径。')
    paths = [local_path(photo) for photo in photos]
    if not all(path.is_file() for path in paths):
        raise ValueError('找不到照片，请核对投放后的相对路径。')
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
    fps = config.get('fps', 60)
    strength = config.get('strength', .85)
    if type(fps) is not int or fps not in (30, 60):
        raise ValueError('fps 只能为 30 或 60。')
    if type(strength) not in (int, float) or not 0 <= strength <= 1.2:
        raise ValueError('strength 应为 0 到 1.2 之间的数字。')
    return paths, subjects, fps, strength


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
    ticks.extend(shot[2] + delay for delay in (2, 7, 29) for shot in SHOTS)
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
                thumbnails[index] = cv.resize(frame, (216, 432), interpolation=cv.INTER_AREA)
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
    paths, subjects, fps, strength = parse_config(args.config_json)
    output = local_path(args.out)
    if output.is_relative_to(PACKAGE) or output.exists():
        raise ValueError('请使用技能包以外、尚不存在的本次输出目录。')
    import cv2 as cv
    from parallax import PrintPhoto

    cv.setNumThreads(4)
    executable = encoder()
    photos = [PrintPhoto(path, subject) for path, subject in zip(paths, subjects)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        run = Path(temporary) / 'run'
        (run / VIDEO).parent.mkdir(parents=True)
        (run / PREVIEW).parent.mkdir()
        encode(executable, photos, fps, strength, run / VIDEO)
        frames = check_video(run / VIDEO, run / PREVIEW, fps)
        run.rename(output)
    relative = output.relative_to(WORKSPACE)
    return {
        'status': 'success',
        'artifact': {'relative_path': (relative / VIDEO).as_posix(), 'mime_type': 'video/mp4',
                     'width': 720, 'height': 1440, 'fps': fps, 'frames': frames},
        'qa': {'keyframes_relative_path': (relative / PREVIEW).as_posix()},
    }


def main():
    parser = argparse.ArgumentParser(description='离线渲染立体拍立得四连拍。')
    parser.add_argument('--out', required=True)
    parser.add_argument('--config-json', required=True)
    args = parser.parse_args()
    try:
        report = render(args)
    except Exception as error:
        report = {'status': 'failed', 'error': {'code': type(error).__name__, 'message': str(error)}}
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report['status'] == 'success' else 1


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    sys.exit(main())
