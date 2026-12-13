import math
from pathlib import Path

import cv2 as cv
import numpy as np

from parallax import HEIGHT, WIDTH


ASSETS = Path(__file__).resolve().parents[1] / 'assets'
CAMERA = ASSETS / 'camera.mp4'
PAPER_WIDTH, PAPER_HEIGHT = 499, 784
WINDOW = np.s_[71:71 + HEIGHT, 38:38 + WIDTH]
CORNERS = np.float32([[0, 0], [498, 0], [498, 783], [0, 783]])
CENTER = (360, 686, 0)
STACKS = [
    [CENTER],
    [(313, 650, -3.1), CENTER],
    [(304, 586, -3.5), (404, 635, 3.1), CENTER],
    [(331, 539, 0), (423, 593, 5), (300, 634, -4.2), CENTER],
]
LIFT = [1226, 1229, 1220, 1168, 1101, 765, 429, 350, 314, 298, 294]
KICK = [0, 1, 4, 11, 23, 61, 39, 22, 10, 3, 0]
SHOTS = [
    (41, 64, 77, [1225, 1215, 1201, 1184, 1162, 1132, 1092, 1036, 955, 835, 689, 569,
                  488, 432, 391, 362, 340, 324, 312, 303, 298, 295, 294], [0]),
    (112, 122, 130, LIFT, KICK),
    (165, 175, 183, LIFT, KICK),
    (217, 228, 235.55, [1226, 1227, 1232, 1200, 1149, 1016, 514, 381, 329, 304, 295, 294],
     [0, 1, 2, 7, 16, 34, 49, 30, 15, 6, 1, 0]),
]
FLIP = [0, 2, 5, 9, 14, 21, 29, 39, 52, 67, 86, 109, 138, 180]
PEAK = 15.7
TICKS = 290


def paper_stock():
    rows, columns = np.indices((PAPER_HEIGHT, PAPER_WIDTH), dtype=np.float32)
    grain = np.random.default_rng(82).normal(0, 1.1, rows.shape)
    tone = grain + 1.4 * np.cos(rows / 240) - 4 * np.exp(-((rows - 662) / 10) ** 2)
    tone += 25 * np.exp(-((rows - 2) / 1.2) ** 2) - 20 * np.exp(-((rows - 782) / 2.2) ** 2)
    tone -= 4 * (np.abs(columns - 249) / 249) ** 12
    paper = np.clip(tone[:, :, None] + [216, 209, 208], 0, 255).astype(np.uint8)
    cv.rectangle(paper, (37, 70), (464, 639), (188, 181, 180), 1, cv.LINE_AA)
    mask = np.zeros(rows.shape, dtype=np.uint8)
    outline = np.int32([[7, 0], [491, 0], [498, 7], [498, 775], [490, 783], [8, 783], [0, 775], [0, 7]])
    cv.fillConvexPoly(mask, outline, 255, cv.LINE_AA)
    return paper, mask, (columns + rows * .25) / 695


FRONT, MASK, LIGHT = paper_stock()
BACK = cv.imdecode(np.fromfile(ASSETS / 'back.png', dtype=np.uint8), cv.IMREAD_COLOR)
if BACK is None or BACK.shape != FRONT.shape:
    raise ValueError('相纸背面资源损坏，请使用完整的技能包。')


def texture(photo, yaw, turn, zoom):
    reverse = yaw < -90
    slope = math.sin(math.radians(yaw + 180 if reverse else yaw))
    if reverse:
        paper = BACK.copy()
    else:
        paper = FRONT.copy()
        paper[WINDOW] = photo.view(turn, zoom)
    if abs(slope) > .001:
        beam = np.exp(-((LIGHT - (.5 - slope * 1.65)) / .19) ** 2)
        glow = abs(slope) * (6 + 40 * beam) + 185 * abs(slope) ** 48
        paper = cv.add(paper, cv.cvtColor(glow.astype(np.uint8), cv.COLOR_GRAY2BGR))
    padded = cv.copyMakeBorder(paper, 1, 1, 1, 1, cv.BORDER_REPLICATE)
    return np.dstack((padded, cv.copyMakeBorder(MASK, 1, 1, 1, 1, cv.BORDER_CONSTANT)))


def project(position, yaw, scale=1):
    center_x, center_y, roll = position
    angle = math.radians(yaw + 180 if yaw < -90 else yaw)
    local = CORNERS - CORNERS.mean(axis=0)
    perspective = 3000 / (3000 + local[:, :1] * math.sin(angle))
    local[:, 0] *= max(.006, math.cos(angle))
    spin = math.radians(roll)
    rotate = np.float32([[math.cos(spin), math.sin(spin)], [-math.sin(spin), math.cos(spin)]])
    return (local * perspective * scale) @ rotate + np.float32([center_x, center_y - .5])


def draw_print(canvas, paper, quad, clip=None, shadow=.11):
    left, top, width, height = cv.boundingRect(quad)
    right = min(canvas.shape[1], left + width + 27)
    bottom = min(clip or canvas.shape[0], top + height + 30)
    left, top = max(left - 24, 0), max(top - 20, 0)
    if bottom <= top or right <= left:
        return
    local = quad - np.float32([left, top])
    patch = canvas[top:bottom, left:right]
    size = (patch.shape[1], patch.shape[0])
    transform = cv.getPerspectiveTransform(CORNERS + 1, local)
    mapped = cv.warpPerspective(paper, transform, size, borderMode=cv.BORDER_REPLICATE)
    if shadow:
        density = np.zeros((size[1] // 3 + 1, size[0] // 3 + 1), dtype=np.float32)
        cv.fillConvexPoly(density, np.int32((local + [3, 7]) / 3), shadow)
        opacity = cv.resize(cv.GaussianBlur(density, (0, 0), 2.8), size)
        cv.multiply(patch, cv.cvtColor(1 - opacity, cv.COLOR_GRAY2BGR), dst=patch, dtype=cv.CV_8U)
    alpha = mapped[:, :, 3].astype(np.float32) / 255
    cv.blendLinear(patch, mapped[:, :, :3], 1 - alpha, alpha, dst=patch)


def sample(values, time):
    return float(np.interp(time, np.arange(len(values)), values))


def angle_at(time, start, reveal):
    if time < reveal:
        return sample(FLIP, (time - start) * (len(FLIP) - 1) / (reveal - start)) - 180
    elapsed = time - reveal
    settle = min(1.0, max(0.0, (33 - elapsed) / 6))
    return PEAK * 1.36 * math.sin(math.pi * elapsed / 5) * math.exp(-.135 * elapsed) * settle


def depth_at(yaw):
    return math.sin(math.radians(max(-PEAK, min(PEAK, yaw)))) / math.sin(math.radians(PEAK))


def scene(photos, fps, strength):
    camera = cv.VideoCapture(str(CAMERA))
    repeat = fps // 30
    try:
        for frame in range(40):
            success, plate = camera.read()
            if not success or plate.shape != (1440, 720, 3):
                raise RuntimeError(f'相机开场素材第 {frame} 帧解码失败。')
            for _ in range(repeat):
                yield plate
    finally:
        camera.release()
    zooms = [1, 1.09, 1.03, 1.06]
    framing = photos[0].framing(strength)
    shots = [(photos[index % len(photos)], framing * (1 if index < len(photos) else zooms[index]))
             for index in range(4)]
    stills = [texture(photo, 0, 0, zoom) for photo, zoom in shots]
    back = texture(None, -180, 0, 1)
    cache_key = None
    for frame in range(40 * repeat, TICKS * repeat):
        time = frame / repeat
        index = sum(time >= shot[0] for shot in SHOTS) - 1
        if index < 0:
            yield plate
            continue
        launch, flip, reveal, lift, kick = SHOTS[index]
        recoil = round(sample(kick, time - launch))
        progress = float(np.clip((time - flip) / 15, 0, 1)) if index else 0
        progress = progress ** 2 * (3 - 2 * progress)
        key = (index, progress, recoil)
        if key != cache_key:
            background = plate.copy()
            if recoil:
                background[1170:1170 + recoil] = plate[1170]
                background[1170 + recoil:] = plate[1170:-recoil]
            for layer in range(index):
                origin = np.float32(STACKS[index - 1][layer])
                target = np.float32(STACKS[index][layer])
                pose = origin + (target - origin) * progress
                draw_print(background, stills[layer], project(pose, 0), shadow=.04 if layer == 0 else .12)
            cache_key = key
        canvas = background.copy()
        yaw = angle_at(time, flip, reveal)
        turn = strength * depth_at(yaw)
        top = sample(lift, time - launch)
        if yaw == -180:
            paper = back
        elif yaw == 0 and turn == 0:
            paper = stills[index]
        else:
            photo, zoom = shots[index]
            paper = texture(photo, yaw, turn, zoom)
        pose = (360, top + PAPER_HEIGHT / 2, 0)
        draw_print(canvas, paper, project(pose, yaw), clip=1225 + recoil, shadow=.12 if index else .04)
        yield canvas
