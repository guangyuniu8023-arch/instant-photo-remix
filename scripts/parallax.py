import cv2 as cv
import numpy as np
from PIL import Image, ImageOps


WIDTH, HEIGHT = 426, 568
ROWS, COLUMNS = np.indices((HEIGHT, WIDTH), dtype=np.float32)
FAR_SHIFT, NEAR_SHIFT = 20.0, -7.0


def read_depth(path, photo, original_size, region):
    width, height = original_size
    with Image.open(path) as file:
        if file.format not in ('PNG', 'JPEG', 'WEBP') or getattr(file, 'is_animated', False):
            raise ValueError('请使用生图工具返回的单张 PNG、JPEG 或 WebP 深度图。')
        source = ImageOps.exif_transpose(file)
        if abs(source.width * height / (source.height * width) - 1) > .01:
            raise ValueError('深度图宽高比不符，请按校正方向后的原图比例重新生成，不能裁切或拉伸。')
        if 'A' in source.getbands() or 'transparency' in source.info:
            if source.convert('RGBA').getchannel('A').getextrema()[0] < 255:
                raise ValueError('深度图不能有透明区域，请生成包含背景的完整灰度图。')
        if source.mode in ('I', 'I;16', 'I;16B'):
            maximum = 65535
        else:
            if source.mode != 'L':
                source = source.convert('RGB')
                preview = np.asarray(source.resize((160, 160), Image.Resampling.BILINEAR))
                if np.percentile(np.ptp(preview, axis=2), 95) > 12:
                    raise ValueError('生图结果含明显色彩，请生成白近黑远的中性灰度图。')
                source = source.convert('L')
            maximum = 255
        scale_x, scale_y = source.width / width, source.height / height
        left, top, right, bottom = region
        box = (left * scale_x, top * scale_y, min(source.width, right * scale_x), min(source.height, bottom * scale_y))
        cropped = source.convert('F').resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR, box=box)
    depth = np.clip(np.asarray(cropped) / maximum, 0, 1)
    low, high = np.percentile(depth, (1, 99))
    if high - low < .06:
        raise ValueError('深度图缺少可用的远近差异，请重新生成。')
    if np.mean((depth > .05) & (depth < .95)) < .01:
        raise ValueError('生图结果接近二值抠图，请生成包含中间距离的连续灰度深度图。')
    gray = np.asarray(photo.convert('L'), dtype=np.float32)
    if abs(cv.matchTemplate(gray, depth, cv.TM_CCOEFF_NORMED)[0, 0]) > .97:
        raise ValueError('生图结果近似原照转黑白，请按空间距离而非亮度生成深度。')
    return depth


def crop_photo(path, subject, outline, depth_path):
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
    depth = read_depth(depth_path, photo, (width, height), region) if depth_path is not None else None
    return cv.cvtColor(np.asarray(photo), cv.COLOR_RGB2BGR), np.clip(bounds, 0, 1), outline, depth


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
    def __init__(self, path, subject=None, outline=None, depth_path=None):
        self.image, bounds, outline, depth = crop_photo(path, subject, outline, depth_path)
        self.center_y = (HEIGHT - 1) * .5
        if outline is not None:
            top, bottom = outline[:, 1].min(), outline[:, 1].max()
            anchor = 1.0 if HEIGHT - 32 < bottom < HEIGHT - 1 else .5
            self.center_y = (HEIGHT - 1) * max(0., min(anchor, float(top) / 72))
        if depth is None:
            mask = separate_subject(self.image, bounds, outline)
            depth = np.where(mask, .72, .07 if outline is not None else .40).astype(np.float32)
            cuts = [0, .55, 1.01]
        else:
            depth = cv.bilateralFilter(depth, 5, .045, 2)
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
