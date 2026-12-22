import time
from collections import defaultdict, deque

import numpy as np
from PIL import Image

ALLOWED_FORMATS = {"PNG", "JPEG"}
MIN_SIDE = 16        # smaller than this: a digit cannot be recognized
MAX_SIDE = 2000      # larger than this: too heavy and suspicious
MAX_ASPECT = 4.0     # width/height ratio above this: not a digit
MIN_INK = 0.005      # less than 0.5% bright pixels: blank image
MAX_INK = 0.60       # more than 60% bright pixels: solid fill, not a digit

RATE_LIMIT = 30      # maximum requests...
RATE_WINDOW = 60.0   # ...within this many seconds


class GuardError(Exception):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.message = message
        self.status = status


def check_format(img: Image.Image) -> None:
    if img.format not in ALLOWED_FORMATS:
        raise GuardError("Only PNG or JPEG images are accepted.", 415)


def check_dimensions(img: Image.Image) -> None:
    w, h = img.size
    if min(w, h) < MIN_SIDE or max(w, h) > MAX_SIDE:
        raise GuardError("Image dimensions are not suitable.", 422)
    if max(w, h) / min(w, h) > MAX_ASPECT:
        raise GuardError("Image aspect ratio is not suitable for a digit.", 422)


def _flatten_gray(img: Image.Image) -> np.ndarray:
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, img)
    return np.array(img.convert("L"), dtype=np.float32)


def check_content(img: Image.Image) -> None:
    arr = _flatten_gray(img)
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    if border.mean() > 127:
        arr = 255 - arr
    ink = float((arr > 50).mean())
    if ink < MIN_INK:
        raise GuardError("The image is blank. Please draw a digit.", 422)
    if ink > MAX_INK:
        raise GuardError("This image does not look like a digit. Please draw only one digit.", 422)


def guard_image(img: Image.Image) -> None:
    check_format(img)
    check_dimensions(img)
    check_content(img)


class RateLimiter:
    def __init__(self, limit: int = RATE_LIMIT, window: float = RATE_WINDOW):
        self.limit = limit
        self.window = window
        self.hits = defaultdict(deque)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        q = self.hits[key]
        while q and now - q[0] > self.window:
            q.popleft()
        if len(q) >= self.limit:
            return False
        q.append(now)
        return True