import numpy as np
import torch
from PIL import Image

USE_NORMALIZE = True  # باید با آموزش یکی باشد
MEAN, STD = 0.1307, 0.3081


def preprocess_image(img: Image.Image) -> torch.Tensor:
    # 1. شفافیت را روی پس‌زمینه سفید می‌گذاریم
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        background = Image.new("RGBA", img.size, (255, 255, 255, 255))
        img = Image.alpha_composite(background, img)

    # 2. تبدیل به خاکستری
    arr = np.array(img.convert("L"), dtype=np.float32)

    # 3. MNIST عدد سفید روی زمینه سیاه دارد؛ اگر حاشیه روشن است، رنگ‌ها را معکوس می‌کنیم
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    if border.mean() > 127:
        arr = 255 - arr

    # 4. برش دادن به ناحیه‌ای که واقعاً عدد در آن است
    ink = arr > 50
    if not ink.any():
        # تصویر خالی است
        return torch.zeros(1, 1, 28, 28)

    rows = np.where(np.any(ink, axis=1))[0]
    cols = np.where(np.any(ink, axis=0))[0]
    digit = arr[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]

    # 5. مقیاس‌دهی به طوری که بزرگ‌ترین بعد عدد ۲۰ پیکسل شود (مثل MNIST)
    h, w = digit.shape
    scale = 20.0 / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    digit = np.array(
        Image.fromarray(digit.astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS),
        dtype=np.float32
    )

    # 6. قرار دادن در وسط بوم ۲۸×۲۸
    canvas = np.zeros((28, 28), dtype=np.float32)
    top, left = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = digit

    # 7. تنظیم بر اساس مرکز جرم (همان روشی که MNIST اصلی استفاده کرده)
    total = canvas.sum()
    if total > 0:
        ys, xs = np.indices(canvas.shape)
        cy = (ys * canvas).sum() / total
        cx = (xs * canvas).sum() / total
        canvas = np.roll(canvas, (int(round(14 - cy)), int(round(14 - cx))), axis=(0, 1))

    # 8. نرمال‌سازی به [0, 1] و در صورت نیاز استاندارد کردن
    x = canvas / 255.0
    if USE_NORMALIZE:
        x = (x - MEAN) / STD

    return torch.tensor(x, dtype=torch.float32).unsqueeze(0).unsqueeze(0)  # (1, 1, 28, 28)