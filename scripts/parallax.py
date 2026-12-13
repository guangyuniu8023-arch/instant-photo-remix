import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageOps


WIDTH, HEIGHT = 426, 568
ROWS, COLUMNS = np.indices((HEIGHT, WIDTH), dtype=np.float32)
FAR_SHIFT, NEAR_SHIFT = 20.0, -7.0
MODEL = Path(__file__).resolve().parents[1] / 'assets' / 'depth-anything-v2-small.onnx'
MODEL_SHA256 = '9fbdc0ba8a0eeef6642dac9f73dd613096572852f67c6363e39182e7f2230b22'


def load_depth_model():
    if not MODEL.is_file():
        raise RuntimeError('缺少包内深度模型，请重新导入完整的技能包。')
    weights = np.fromfile(MODEL, dtype=np.uint8)
    if hashlib.sha256(weights).hexdigest() != MODEL_SHA256:
        raise RuntimeError('包内深度模型校验失败，请重新导入完整的技能包。')
    try:
        import onnxruntime as ort
    except ImportError:
        try:
            network = cv.dnn.readNetFromONNX(weights)
        except (AttributeError, cv.error) as error:
            raise RuntimeError('当前环境无法加载深度模型，需要 OpenCV DNN 4.8.1+ 或 ONNX Runtime CPU。') from error

        def predict(pixels):
            network.setInput(pixels)
            return network.forward()
    else:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        session = ort.InferenceSession(str(MODEL), options, providers=['CPUExecutionProvider'])

        def predict(pixels):
            return session.run(['predicted_depth'], {'pixel_values': pixels})[0]

    return predict


def estimate_depth(photo, predict):
    image = cv.resize(photo, (420, 560), interpolation=cv.INTER_AREA)
    rgb = cv.cvtColor(image, cv.COLOR_BGR2RGB).astype(np.float32) / 255
    rgb -= np.float32([.485, .456, .406])
    rgb /= np.float32([.229, .224, .225])
    depth = predict(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None])).squeeze()
    if depth.shape != (560, 420) or not np.isfinite(depth).all():
        raise RuntimeError('深度模型输出不完整，已停止渲染。')
    low, high = np.percentile(depth, [2, 98]).astype(np.float32)
    if high - low < 1e-5:
        raise ValueError('无法分辨远近，请换一张前后景清晰的照片。')
    depth = np.clip((depth - low) / (high - low), 0, 1)
    return cv.resize(depth, (WIDTH, HEIGHT), interpolation=cv.INTER_LINEAR)


def crop_photo(path, subject, outline):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image)
        if 'A' in image.getbands() or 'transparency' in image.info:
            layer = image.convert('RGBA')
            image = Image.new('RGB', layer.size, 'white')
            image.paste(layer, mask=layer.getchannel('A'))
        width, height = image.size
        scale = min(width / WIDTH, height / HEIGHT)
        span_x, span_y = min(width, WIDTH * scale), min(height, HEIGHT * scale)
        left, top, right, bottom = subject or (0, 0, 1, 1)
        origin_x = min(width - span_x, max(0, (left + right) * width / 2 - span_x / 2))
        origin_y = min(height - span_y, max(0, (top + bottom) * height / 2 - span_y / 2))
        region = (origin_x, origin_y, origin_x + span_x, origin_y + span_y)
        photo = image.convert('RGB').resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS, box=region)
    bounds = (.14, .08, .86, .97)
    if subject:
        bounds = ((left * width - origin_x) / span_x, (top * height - origin_y) / span_y,
                  (right * width - origin_x) / span_x, (bottom * height - origin_y) / span_y)
    if outline is not None:
        points = np.asarray(outline) * [width, height] - [origin_x, origin_y]
        outline = np.rint(points / [span_x, span_y] * [WIDTH, HEIGHT]).astype(np.int32)
    return cv.cvtColor(np.asarray(photo), cv.COLOR_RGB2BGR), np.clip(bounds, 0, 1), outline


def subject_seeds(bounds, outline):
    if outline is not None:
        shape = np.zeros((HEIGHT, WIDTH), np.uint8)
        cv.fillPoly(shape, [outline], 1)
        if cv.contourArea(outline) < 1 or shape.sum() < 5:
            raise ValueError('主体轮廓未覆盖有效区域，请检查原图坐标和主体框。')
        brush = cv.getStructuringElement(cv.MORPH_ELLIPSE, (23, 23))
        seeds = np.where(shape, cv.GC_PR_FGD, cv.GC_PR_BGD).astype(np.uint8)
        seeds[cv.dilate(shape, brush) == 0] = cv.GC_BGD
        seeds[cv.erode(shape, brush) == 1] = cv.GC_FGD
        return seeds, shape

    left, top, right, bottom = bounds
    horizontal = np.abs((COLUMNS / WIDTH - (left + right) / 2) * 2 / (right - left))
    vertical = (ROWS / HEIGHT - (top + bottom) / 2) * 2 / (bottom - top)
    radius = horizontal ** 3 + np.abs(vertical) ** 3
    seeds = np.where(radius < .65, cv.GC_PR_FGD, cv.GC_PR_BGD).astype(np.uint8)
    seeds[radius > 1.85] = cv.GC_BGD
    seeds[(horizontal < .15) & (vertical > -.52) & (vertical < .35)] = cv.GC_FGD
    return seeds, (radius < .4).astype(np.uint8)


def separate_subject(photo, bounds, outline):
    seeds, prior = subject_seeds(bounds, outline)
    if not np.any(seeds == cv.GC_PR_BGD) or not np.any(seeds == cv.GC_FGD):
        return prior
    cv.setRNGSeed(83)
    cv.grabCut(photo, seeds, None, None, None, 3 if outline is None else 4, cv.GC_INIT_WITH_MASK)
    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))
    mask = cv.morphologyEx(seeds & 1, cv.MORPH_CLOSE, kernel)
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel)
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    sizes = stats[:, cv.CC_STAT_AREA]
    sizes[0] = 0
    mask = (sizes[labels] >= max(1, .01 * sizes.sum())).astype(np.uint8)
    if mask.sum() < .3 * prior.sum() or mask.mean() > .92:
        return prior
    return mask


def extend_occluded(values, known):
    weights = known.astype(np.float32)
    colors = values * weights[:, :, None]
    levels = []
    while min(weights.shape) > 1:
        levels.append((colors, weights))
        colors, weights = cv.pyrDown(colors), cv.pyrDown(weights)
    filled = colors / np.maximum(weights[:, :, None], 1e-10)
    for colors, weights in reversed(levels):
        coarse = cv.pyrUp(filled, dstsize=weights.shape[::-1])
        confidence = np.minimum(weights * 5, 1)[:, :, None]
        filled = coarse * (1 - confidence) + colors * (confidence / np.maximum(weights[:, :, None], 1e-10))
    return filled


def refine_alpha(gray, alpha):
    def mean(values):
        return cv.boxFilter(values, -1, (11, 11))

    luminance, coverage = mean(gray), mean(alpha)
    covariance = mean(gray * alpha) - luminance * coverage
    slope = covariance / (mean(gray * gray) - luminance * luminance + 90)
    guided = mean(slope) * gray + mean(coverage - slope * luminance)
    return .88 * np.clip(guided, 0, 1) + .12 * alpha


def surfaces(photo, depth, cuts):
    rigid = len(cuts) == 3
    diameter = 13 if rigid else 7
    nearest = cv.dilate(depth, np.ones((diameter, diameter), np.uint8))
    gray = cv.cvtColor(photo, cv.COLOR_BGR2GRAY).astype(np.float32)
    for lower, upper in zip(cuts, cuts[1:]):
        visible = (depth >= lower) & (depth < upper)
        if not visible.any():
            continue
        matte = (depth >= lower).astype(np.float32)
        layer = np.dstack((photo, matte, depth))
        if upper < 1:
            occluded = (nearest >= upper) & (nearest - depth > .1)
            known = (depth < upper + .035) & ~occluded
            if not known.any():
                known = visible
            layer = extend_occluded(layer, known)
        alpha = layer[:, :, 3]
        if rigid:
            relief = float(depth[visible][0])
        else:
            local = np.clip(layer[:, :, 4], lower, upper)
            weight = cv.GaussianBlur(alpha, (0, 0), 6)
            relief = cv.GaussianBlur(local * alpha, (0, 0), 6) / np.maximum(weight, .00001)
            relief = np.where(weight > .0001, relief, lower)
        offset = FAR_SHIFT + (NEAR_SHIFT - FAR_SHIFT) * relief
        if lower > 0:
            alpha = refine_alpha(gray, alpha)
        layer[:, :, 3] = cv.GaussianBlur(alpha, (5, 5), .6) * 255
        yield np.rint(layer[:, :, :4]).clip(0, 255).astype(np.uint8), offset


class PrintPhoto:
    def __init__(self, path, subject, outline, model):
        self.image, bounds, outline = crop_photo(path, subject, outline)
        self.center_y = (HEIGHT - 1) * .5
        if outline is not None:
            top, bottom = outline[:, 1].min(), outline[:, 1].max()
            anchor = 1.0 if HEIGHT - 32 < bottom < HEIGHT - 1 else .5
            self.center_y = (HEIGHT - 1) * max(0., min(anchor, float(top) / 72))
        if model is None:
            mask = separate_subject(self.image, bounds, outline)
            depth = np.where(mask, .72, .07 if outline is not None else .40).astype(np.float32)
            cuts = [0, .55, 1.01]
        else:
            depth = cv.bilateralFilter(estimate_depth(self.image, model), 5, .045, 2)
            self.depth_gray = np.rint(depth * 255).astype(np.uint8)
            cuts = [0, .25, .50, .75, 1.01]
        self.layers = list(surfaces(self.image, depth, cuts))

    def depth_preview(self):
        overlay = self.image.copy()
        overlay[cv.Canny(self.depth_gray, 38, 72) > 0] = (25, 13, 244)
        return np.hstack([self.image, cv.cvtColor(self.depth_gray, cv.COLOR_GRAY2BGR), overlay])

    @staticmethod
    def framing(strength):
        return (WIDTH - 1) / (WIDTH - 1 - 2 * FAR_SHIFT * strength)

    def view(self, turn, zoom=1.0):
        if abs(turn) < .001 and zoom == 1:
            return self.image
        rows = (ROWS - self.center_y) / zoom + self.center_y
        columns = (COLUMNS - (WIDTH - 1) / 2) / zoom + (WIDTH - 1) / 2
        if abs(turn) < .08:
            still = cv.remap(self.image, columns, rows, cv.INTER_LINEAR)
            if abs(turn) < .001:
                return still
        result = None
        for surface, offset in self.layers:
            if np.isscalar(offset):
                source = columns + turn * offset
            else:
                source = columns
                for _ in range(2):
                    shift = cv.remap(offset, source, rows, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
                    source = columns + turn * shift
            sample = cv.remap(surface, source, rows, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
            if result is None:
                result = sample[:, :, :3].copy()
            else:
                alpha = sample[:, :, 3].astype(np.float32) / 255
                result = cv.blendLinear(result, sample[:, :, :3], 1 - alpha, alpha)
        if abs(turn) < .08:
            mix = abs(turn) / .08
            result = cv.addWeighted(result, mix, still, 1 - mix, 0)
        return result
