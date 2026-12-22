import base64
import io

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

from agent import DigitAgent
from code_api import router as code_router
from guard import GuardError, RateLimiter, check_dimensions, check_format

MAX_BYTES = 5 * 1024 * 1024  # 5 MB upload limit

agent = DigitAgent()  # loads the model once at startup
limiter = RateLimiter()

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # restrict to your own domain in production
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(code_router)


class ImagePayload(BaseModel):
    image: str  # data URL or raw base64 string


@app.post("/predict")
def predict(payload: ImagePayload, request: Request):
    client = request.client.host if request.client else "unknown"
    if not limiter.allow(client):
        raise HTTPException(429, "Too many requests. Please wait a moment.")

    try:
        raw = base64.b64decode(payload.image.split(",")[-1])
    except Exception:
        raise HTTPException(400, "Invalid base64 data")
    if len(raw) > MAX_BYTES:
        raise HTTPException(413, "Image is too large")

    try:
        img = Image.open(io.BytesIO(raw))
        check_format(img)
        check_dimensions(img)
        img.load()
    except GuardError as e:
        raise HTTPException(e.status, e.message)
    except Exception:
        raise HTTPException(400, "Invalid image file")

    try:
        decision = agent.run(img)
    except GuardError as e:
        raise HTTPException(e.status, e.message)
    return agent.to_dict(decision)