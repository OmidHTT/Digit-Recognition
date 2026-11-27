import base64
import io

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

from agent import DigitAgent

MAX_BYTES = 5 * 1024 * 1024

agent = DigitAgent()  # مدل فقط یک بار اینجا لود می‌شود

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ImagePayload(BaseModel):
    image: str


@app.post("/predict")
def predict(payload: ImagePayload):
    try:
        raw = base64.b64decode(payload.image.split(",")[-1])
    except Exception:
        raise HTTPException(400, "داده base64 نامعتبر است")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "حجم تصویر زیاد است")
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception:
        raise HTTPException(400, "فایل تصویر معتبر نیست")

    decision = agent.run(img)
    return agent.to_dict(decision)