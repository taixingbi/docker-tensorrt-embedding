from typing import Literal, Union

from pydantic import BaseModel


class EmbeddingRequest(BaseModel):
    model: str | None = None
    input: Union[str, list[str]]
    # OpenAI SDKs default to base64; "float" returns a plain list
    encoding_format: Literal["float", "base64"] = "float"


class EmbeddingData(BaseModel):
    object: str = "embedding"
    index: int
    embedding: Union[list[float], str]


class EmbeddingUsage(BaseModel):
    prompt_tokens: int
    total_tokens: int


class EmbeddingResponse(BaseModel):
    object: str = "list"
    model: str
    data: list[EmbeddingData]
    usage: EmbeddingUsage
