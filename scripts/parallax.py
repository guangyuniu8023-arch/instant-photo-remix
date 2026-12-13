import cv2 as cv
import numpy as np
from PIL import Image, ImageOps


WIDTH, HEIGHT = 426, 568
ROWS, COLUMNS = np.indices((HEIGHT, WIDTH), dtype=np.float32)
EDGE = np.clip(np.minimum(COLUMNS, WIDTH - 1 - COLUMNS) / 56, 0, 1)
EDGE = EDGE * EDGE * (3 - 2 * EDGE)


def crop_photo(path, subject):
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
    return cv.cvtColor(np.asarray(photo), cv.COLOR_RGB2BGR), np.clip(bounds, 0, 1)


def separate_subject(photo, bounds):
    small = cv.resize(photo, (WIDTH // 2, HEIGHT // 2), interpolation=cv.INTER_AREA)
    left, top, right, bottom = bounds
    horizontal = (COLUMNS[::2, ::2] / WIDTH - (left + right) / 2) * 2 / (right - left)
    vertical = (ROWS[::2, ::2] / HEIGHT - (top + bottom) / 2) * 2 / (bottom - top)
    radius = np.abs(horizontal) ** 2.6 + np.abs(vertical) ** 2.6
    prior = np.exp(-1.35 * radius)
    seeds = np.where(radius < .74, cv.GC_PR_FGD, cv.GC_PR_BGD).astype(np.uint8)
    seeds[radius > 1.45] = cv.GC_BGD
    seeds[(np.abs(horizontal) < .14) & (vertical > -.55) & (vertical < .25)] = cv.GC_FGD
    cv.setRNGSeed(83)
    cv.grabCut(small, seeds, None, None, None, 4, cv.GC_INIT_WITH_MASK)
    mask = cv.morphologyEx(seeds & 1, cv.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    minimum = .015 * prior.sum()
    mask.fill(0)
    for contour in contours:
        if cv.contourArea(contour) >= minimum:
            cv.drawContours(mask, [contour], 0, 1, cv.FILLED)
    coverage = mask.sum() / max(1, np.count_nonzero(radius < 1))
    confidence = float(np.clip(min((coverage - .09) * 4, (1.4 - coverage) * 3), 0, 1))
    matte = cv.resize(mask.astype(np.float32), (WIDTH, HEIGHT))
    return matte, cv.resize(prior.astype(np.float32), (WIDTH, HEIGHT)), confidence


def edge_confidence(image, matte):
    kernel = np.ones((7, 7), np.uint8)
    outline = cv.morphologyEx(matte, cv.MORPH_GRADIENT, kernel)
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    contrast = cv.morphologyEx(gray, cv.MORPH_GRADIENT, kernel).astype(np.float32)
    uncertain = outline * np.clip(1 - contrast / 42, 0, 1)
    uncertain = cv.dilate(uncertain, np.ones((23, 23), np.uint8))
    return 1 - cv.GaussianBlur(uncertain, (0, 0), 9)


class PrintPhoto:
    def __init__(self, path, subject=None):
        self.image, bounds = crop_photo(path, subject)
        matte, prior, confidence = separate_subject(self.image, bounds)
        distance = 18 - 10 * (ROWS / HEIGHT) ** 2
        self.background = None
        if confidence < .1:
            self.near = EDGE * (distance * (1 - prior) - 4)
            return
        soft = cv.GaussianBlur(matte, (0, 0), 21)
        depth = confidence * soft + (1 - confidence) * prior
        gap = EDGE * distance * (.78 * confidence) * np.clip(prior * 7, .08, 1)
        gap *= edge_confidence(self.image, matte)
        self.near = EDGE * (distance * (1 - depth) - 4 - prior * 1.5) - gap * (1 - depth)
        self.far = self.near + gap
        alpha = cv.GaussianBlur(cv.dilate(matte, np.ones((7, 7), np.uint8)), (0, 0), 2.2)
        self.reveal = (1 - alpha) * np.clip(gap / 5, 0, 1)
        hidden = cv.dilate((matte > .4).astype(np.uint8), np.ones((15, 15), np.uint8))
        self.background = cv.inpaint(self.image, hidden, 3, cv.INPAINT_NS)

    def view(self, turn, zoom=1.0):
        if abs(turn) < .001 and zoom == 1:
            return self.image
        rows = (ROWS - (HEIGHT - 1) / 2) / zoom + (HEIGHT - 1) / 2
        columns = (COLUMNS - (WIDTH - 1) / 2) / zoom + (WIDTH - 1) / 2

        def warp(pixels, offset):
            if zoom != 1:
                offset = cv.remap(offset, columns, rows, cv.INTER_LINEAR)
            return cv.remap(pixels, columns + turn * offset, rows, cv.INTER_LINEAR,
                            borderMode=cv.BORDER_REPLICATE)

        front = warp(self.image, self.near)
        if self.background is None or abs(turn) < .001:
            return front
        back = warp(self.background, self.far)
        weight = warp(self.reveal, self.near) * min(1, abs(turn) / .22)
        return cv.blendLinear(front, back, 1 - weight, weight)
