import base64
import logging
import os
import time
from contextlib import asynccontextmanager

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import ORJSONResponse
from transformers import AutoTokenizer

from app.runtime import TensorRTEmbeddingRuntime
from app.schemas import (
    EmbeddingData,
    EmbeddingRequest,
    EmbeddingResponse,
    EmbeddingUsage,
)

logger = logging.getLogger("tensorrt-embedding")

MODEL_ID = os.getenv("MODEL_ID", "BAAI/bge-small-en-v1.5")
ENGINE_PATH = os.getenv("ENGINE_PATH", "/models/model.plan")
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "32"))
MAX_LENGTH = int(os.getenv("MAX_LENGTH", "512"))

tokenizer: AutoTokenizer | None = None
runtime: TensorRTEmbeddingRuntime | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global tokenizer, runtime

    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    runtime = TensorRTEmbeddingRuntime(ENGINE_PATH)

    # Warmup: min and max profile shapes, so first real requests
    # don't pay for lazy CUDA/TensorRT initialization.
    with torch.inference_mode():
        for batch, length in ((1, 8), (MAX_BATCH_SIZE, MAX_LENGTH)):
            tokens = tokenizer(
                ["warmup"] * batch,
                padding="max_length",
                truncation=True,
                max_length=length,
                return_tensors="pt",
            )
            runtime.infer(tokens["input_ids"], tokens["attention_mask"])

    logger.info(
        "Ready: model=%s engine=%s (%.1fs)",
        MODEL_ID,
        ENGINE_PATH,
        time.perf_counter() - start,
    )

    yield


app = FastAPI(
    title="TensorRT Embedding Server",
    lifespan=lifespan,
    default_response_class=ORJSONResponse,
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model": MODEL_ID,
        "backend": "TensorRT",
    }


def encode_embedding(vector: np.ndarray, encoding_format: str):
    if encoding_format == "base64":
        return base64.b64encode(vector.tobytes()).decode("ascii")
    return vector.tolist()


@app.post("/v1/embeddings")
def create_embeddings(request: EmbeddingRequest) -> EmbeddingResponse:
    texts = (
        [request.input]
        if isinstance(request.input, str)
        else request.input
    )

    if not texts:
        raise HTTPException(400, "Input must not be empty")

    if any(not isinstance(text, str) or not text for text in texts):
        raise HTTPException(400, "Each input must be a non-empty string")

    if len(texts) > MAX_BATCH_SIZE:
        raise HTTPException(400, f"Maximum batch size is {MAX_BATCH_SIZE}")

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

    # float32 both for JSON precision and for OpenAI-compatible base64
    vectors = vectors.float().cpu().numpy()

    prompt_tokens = int(tokens["attention_mask"].sum().item())

    return EmbeddingResponse(
        model=request.model or MODEL_ID,
        data=[
            EmbeddingData(
                index=index,
                embedding=encode_embedding(vector, request.encoding_format),
            )
            for index, vector in enumerate(vectors)
        ],
        usage=EmbeddingUsage(
            prompt_tokens=prompt_tokens,
            total_tokens=prompt_tokens,
        ),
    )
