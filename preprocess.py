import numpy as np
import torch
from PIL import Image

USE_NORMALIZE = True  # must match the training setup
MEAN, STD = 0.1307, 0.3081


def preprocess_image(img: Image.Image) -> torch.Tensor:
    # 1. Place transparent pixels on a white background
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)

    # 2. Convert to grayscale
    arr = np.array(img.convert("L"), dtype=np.float32)

    # 3. MNIST uses white digits on a black background.
    #    If the border is bright, invert the colors.
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    if border.mean() > 127:
        arr = 255 - arr

    # 4. Crop to the region that actually contains the digit
    ink = arr > 50
    if not ink.any():
        # Blank image
        return torch.zeros(1, 1, 28, 28)

    rows = np.where(np.any(ink, axis=1))[0]
    cols = np.where(np.any(ink, axis=0))[0]
    digit = arr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    # 5. Scale so the longest side becomes 20 pixels (as in MNIST)
    h, w = digit.shape
    scale = 20.0 / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    digit = np.array(
        Image.fromarray(digit.astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS),
        dtype=np.float32
    )

    # 6. Center the digit on a 28x28 canvas
    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = digit

    # 7. Shift the digit so its center of mass is at the center (as in original MNIST)
    total = canvas.sum()
    if total > 0:
        ys, xs = np.indices(canvas.shape)
        cy = (ys * canvas).sum() / total
        cx = (xs * canvas).sum() / total
        canvas = np.roll(canvas, (int(round(14 - cy)), int(round(14 - cx))), axis=(0, 1))

    # 8. Scale to [0, 1], then standardize if enabled
    x = canvas / 255.0
    if USE_NORMALIZE:
        x = (x - MEAN) / STD

    return torch.tensor(x, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)