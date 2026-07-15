from typing import Union

from pydantic import BaseModel


class EmbeddingRequest(BaseModel):
    model: str | None = None
    input: Union[str, list[str]]


class EmbeddingData(BaseModel):
    object: str = "embedding"
    index: int
    embedding: list[float]


class EmbeddingUsage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingResponse(BaseModel):
    object: str = "list"
    model: str
    data: list[EmbeddingData]
    usage: EmbeddingUsage
