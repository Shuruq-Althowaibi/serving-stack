"""serving-stack: the FastAPI service (week 2, CPU, tiny model).

This is the starter. GET /health is done for you and works as soon as the model
loads: treat it as the worked example. Your job is the two routes marked TODO.
Correctness before speed. The model runs on CPU this week; do not add a GPU.

Run it:
    uvicorn main:app --host 0.0.0.0 --port 8000

Model: Qwen/Qwen2.5-0.5B-Instruct (about 0.5B params; loads on CPU in seconds
once cached). The first ever load downloads weights; the prep-week verify-env
pass pre-seeded the Hugging Face cache, so a cached load is fast.
"""
from __future__ import annotations

import os
import time
import uuid

import torch
from fastapi import FastAPI
from transformers import AutoModelForCausalLM, AutoTokenizer

from schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    Choice,
    HealthResponse,
    ModelCard,
    ModelList,
    ResponseMessage,
    Usage,
)

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")

app = FastAPI(title="serving-stack", version="wk2")

# Load once at import time. CPU only this week.
print(f"loading {MODEL_ID} on cpu ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
model.to("cpu")
model.eval()
print("model ready")


# ---------------------------------------------------------------------------
# GET /health  -- DONE. This is the worked example. Copy its shape.
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness and readiness."""
    return HealthResponse(status="ok", model=MODEL_ID)


# ---------------------------------------------------------------------------
# GET /v1/models  -- Step 2: Implemented
# ---------------------------------------------------------------------------
@app.get("/v1/models", response_model=ModelList)
def list_models() -> ModelList:
    """List the served model id(s)."""
    now = int(time.time())
    card = ModelCard(
        id=MODEL_ID,
        created=now,
        owned_by="serving-stack"
    )
    return ModelList(data=[card])


# ---------------------------------------------------------------------------
# POST /v1/chat/completions  -- Step 3: Implemented (non-streaming)
# ---------------------------------------------------------------------------
@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
def chat_completions(req: ChatCompletionRequest) -> ChatCompletionResponse:
    """Run the model over the messages and return an OpenAI-compatible completion."""
    # 1. Build the prompt with the chat template
    messages_dict = [m.model_dump() for m in req.messages]
    input_ids = tokenizer.apply_chat_template(
        messages_dict,
        add_generation_prompt=True,
        return_tensors="pt"
    )

    # 2. Count prompt tokens
    prompt_tokens = input_ids.shape[1]

    # 3. Generate (no_grad, do_sample based on temperature > 0)
    gen_kwargs = {
        "max_new_tokens": req.max_tokens if req.max_tokens is not None else 128,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if req.temperature and req.temperature > 0:
        gen_kwargs["do_sample"] = True
        gen_kwargs["temperature"] = req.temperature
    else:
        gen_kwargs["do_sample"] = False

    with torch.no_grad():
        out = model.generate(input_ids, **gen_kwargs)

    # 4. Extract completion tokens and count them
    new_tokens = out[0][prompt_tokens:]
    completion_tokens = len(new_tokens)

    # 5. Decode only the new tokens
    text = tokenizer.decode(new_tokens, skip_special_tokens=True)

    # 6. Determine finish reason
    if req.max_tokens is not None and completion_tokens >= req.max_tokens:
        finish_reason = "length"
    else:
        finish_reason = "stop"

    # 7. Assemble and return the ChatCompletionResponse
    choice = Choice(
        index=0,
        message=ResponseMessage(role="assistant", content=text),
        finish_reason=finish_reason
    )
    usage = Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens
    )

    return ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex}",
        created=int(time.time()),
        model=req.model,
        choices=[choice],
        usage=usage
    )
