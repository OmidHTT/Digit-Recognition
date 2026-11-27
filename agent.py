from dataclasses import dataclass, asdict
import torch
import torch.nn.functional as F
from PIL import Image

from model_big import BigDigitNet
from preprocess import preprocess_image

ACCEPT_THRESHOLD = 0.80   # بالاتر از این: قطعی
UNCERTAIN_THRESHOLD = 0.40  # بین این دو: درخواست تصحیح


@dataclass
class Decision:
    status: str                 # accepted | uncertain | rejected
    digit: int | None
    confidence: float
    top3: list
    message: str


class DigitAgent:
    def __init__(self, weights_path="models/big_mnist.pth", device="cpu"):
        self.device = torch.device(device)
        self.model = BigDigitNet()
        self.model.load_state_dict(
            torch.load(weights_path, map_location=self.device))
        self.model.eval()

    def run(self, img: Image.Image) -> Decision:
        x = preprocess_image(img).to(self.device)

        # تصویر خالی: preprocess یک تنسور صفر برمی‌گرداند
        if x.abs().sum().item() == 0:
            return Decision("rejected", None, 0.0, [],
                            "تصویر خالی است. لطفاً یک عدد بکشید.")

        with torch.inference_mode():
            probs = F.softmax(self.model(x), dim=1)[0]

        conf, idx = probs.max(0)
        top = probs.topk(3)
        top3 = [{"digit": int(i), "p": round(float(p), 4)}
                for p, i in zip(top.values, top.indices)]
        c = round(float(conf), 4)
        d = int(idx)

        if c >= ACCEPT_THRESHOLD:
            return Decision("accepted", d, c, top3, f"عدد {d} تشخیص داده شد.")
        if c >= UNCERTAIN_THRESHOLD:
            return Decision("uncertain", d, c, top3,
                            "مطمئن نیستم. لطفاً عدد را بزرگ‌تر و واضح‌تر بکشید.")
        return Decision("rejected", None, c, top3,
                        "عدد قابل تشخیص نیست. لطفاً دوباره بکشید.")

    def to_dict(self, d: Decision) -> dict:
        return asdict(d)