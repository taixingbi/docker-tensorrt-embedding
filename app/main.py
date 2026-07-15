import os
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from transformers import AutoTokenizer

from app.runtime import TensorRTEmbeddingRuntime
from app.schemas import (
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingUsage,
)

MODEL_ID = os.getenv(
    "MODEL_ID",
    "BAAI/bge-small-en-v1.5",
)
ENGINE_PATH = os.getenv(
    "ENGINE_PATH",
    "/models/model.plan",
)
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "32"))
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "512"))

tokenizer = None
runtime = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, runtime

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    runtime = TensorRTEmbeddingRuntime(ENGINE_PATH)

    # Warmup
    tokens = tokenizer(
        ["warmup"],
        return_tensors="pt",
        padding=True,
    )

    with torch.inference_mode():
        runtime.infer(
            tokens["input_ids"],
            tokens["attention_mask"],
        )

    yield


app = FastAPI(
    title="TensorRT Embedding Server",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": MODEL_ID,
        "backend": "TensorRT",
    }


@app.post("/v1/embeddings")
def create_embeddings(request: EmbeddingRequest) -> EmbeddingResponse:
    texts = (
        [request.input]
        if isinstance(request.input, str)
        else request.input
    )

    if not texts:
        raise HTTPException(400, "Input must not be empty")

    if len(texts) > MAX_BATCH_SIZE:
        raise HTTPException(
            400,
            f"Maximum batch size is {MAX_BATCH_SIZE}",
        )

    tokens = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    with torch.inference_mode():
        vectors = runtime.infer(
            tokens["input_ids"],
            tokens["attention_mask"],
        )

    vectors = vectors.float().cpu().tolist()

    prompt_tokens = int(tokens["attention_mask"].sum().item())

    return EmbeddingResponse(
        model=MODEL_ID,
        data=[
            EmbeddingData(index=index, embedding=vector)
            for index, vector in enumerate(vectors)
        ],
        usage=EmbeddingUsage(
            prompt_tokens=prompt_tokens,
            total_tokens=prompt_tokens,
        ),
    )
