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

import numpy as np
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


def verify(
    model: torch.nn.Module,
    onnx_path: Path,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> None:
    """Compare ONNX Runtime output against the PyTorch wrapper."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed, skipping verification")
        return

    session = ort.InferenceSession(
        str(onnx_path),
        providers=["CPUExecutionProvider"],
    )
    (onnx_out,) = session.run(
        ["embeddings"],
        {
            "input_ids": input_ids.numpy(),
            "attention_mask": attention_mask.numpy(),
        },
    )

    with torch.inference_mode():
        torch_out = model(input_ids, attention_mask).numpy()

    max_diff = float(np.abs(onnx_out - torch_out).max())
    print(f"Verification: max abs diff vs PyTorch = {max_diff:.2e}")
    if max_diff > 1e-4:
        raise RuntimeError("ONNX output diverges from PyTorch output")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--output", default="/models/model.onnx")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip the ONNX Runtime vs PyTorch comparison",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model = EmbeddingModel(args.model_id).eval()

    tokens = tokenizer(
        ["export sample", "second sample for dynamic batch"],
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

    with torch.inference_mode():
        hidden = model(input_ids, attention_mask).shape[-1]

    print(f"Exported {args.model_id} to {output_path} (dim={hidden})")

    if not args.skip_verify:
        verify(model, output_path, input_ids, attention_mask)


if __name__ == "__main__":
    main()
