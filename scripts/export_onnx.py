"""Export a Hugging Face encoder to ONNX with pooling + L2 norm baked in.

The exported graph takes (input_ids, attention_mask) and outputs a single
"embeddings" tensor of shape (batch, hidden), already CLS-pooled and
L2-normalized, so the TensorRT engine output can be returned as-is.

Usage:
    python3 scripts/export_onnx.py \
        --model-id BAAI/bge-small-en-v1.5 \
        --output /models/model.onnx
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer


class EmbeddingModel(torch.nn.Module):
    def __init__(self, model_id: str) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_id)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # BGE models use CLS pooling
        pooled = outputs.last_hidden_state[:, 0]

        return torch.nn.functional.normalize(pooled, p=2, dim=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-id",
        default="BAAI/bge-small-en-v1.5",
    )
    parser.add_argument(
        "--output",
        default="/models/model.onnx",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = EmbeddingModel(args.model_id).eval()

    tokens = tokenizer(
        ["export sample"],
        return_tensors="pt",
        padding=True,
    )

    input_ids = tokens["input_ids"].to(torch.int32)
    attention_mask = tokens["attention_mask"].to(torch.int32)

    torch.onnx.export(
        model,
        (input_ids, attention_mask),
        str(output_path),
        input_names=["input_ids", "attention_mask"],
        output_names=["embeddings"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "embeddings": {0: "batch"},
        },
        opset_version=args.opset,
    )

    print(f"Exported {args.model_id} to {output_path}")


if __name__ == "__main__":
    main()
