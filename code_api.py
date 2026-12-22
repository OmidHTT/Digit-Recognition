import time
import uuid
from typing import List, Optional

import torch
from fastapi import APIRouter
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "Qwen/Qwen2.5-Coder-0.5B-Instruct"
ADAPTER_DIR = "models/code-lora-adapter"

router = APIRouter()
_cache = {}


def _load_code_model():
    # The model is loaded only on the first request so that server startup stays fast
    if "model" not in _cache:
        tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
        base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
        model = PeftModel.from_pretrained(base, ADAPTER_DIR)
        model.eval()
        _cache["tokenizer"] = tokenizer
        _cache["model"] = model
    return _cache["tokenizer"], _cache["model"]


# ---------- Simple endpoint for direct testing ----------

class CodeRequest(BaseModel):
    question: str
    max_new_tokens: int = 200


@router.post("/code")
def answer_code(req: CodeRequest):
    tokenizer, model = _load_code_model()

    prompt = f"### Question:\n{req.question}\n\n### Answer:\n"
    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=req.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return {"answer": answer}


# ---------- OpenAI-compatible endpoints for OpenClaw ----------

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str
    messages: List[ChatMessage]
    max_tokens: Optional[int] = 200
    temperature: Optional[float] = 0.0


@router.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [{"id": "digit-code-lora", "object": "model", "owned_by": "local"}],
    }


@router.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    tokenizer, model = _load_code_model()

    system_text = "\n".join(m.content for m in req.messages if m.role == "system")
    question = next((m.content for m in reversed(req.messages) if m.role == "user"), "")
    if system_text:
        question = system_text + "\n\n" + question

    prompt = f"### Question:\n{question}\n\n### Answer:\n"
    inputs = tokenizer(prompt, return_tensors="pt")

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=req.max_tokens or 200,
            do_sample=req.temperature > 0,
            temperature=req.temperature if req.temperature > 0 else None,
            pad_token_id=tokenizer.pad_token_id,
        )

    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    return {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": answer},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": inputs["input_ids"].shape[1],
            "completion_tokens": len(new_tokens),
            "total_tokens": inputs["input_ids"].shape[1] + len(new_tokens),
        },
    }