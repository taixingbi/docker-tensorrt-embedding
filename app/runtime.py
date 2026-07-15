from pathlib import Path

import tensorrt as trt
import torch


class TensorRTEmbeddingRuntime:
    def __init__(self, engine_path: str) -> None:
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)

        engine_bytes = Path(engine_path).read_bytes()
        self.engine = runtime.deserialize_cuda_engine(engine_bytes)

        if self.engine is None:
            raise RuntimeError("Unable to deserialize TensorRT engine")

        self.context = self.engine.create_execution_context()

        if self.context is None:
            raise RuntimeError("Unable to create TensorRT execution context")

    def infer(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        input_ids = input_ids.to(
            device="cuda",
            dtype=torch.int32,
        ).contiguous()

        attention_mask = attention_mask.to(
            device="cuda",
            dtype=torch.int32,
        ).contiguous()

        batch_size = input_ids.shape[0]

        self.context.set_input_shape(
            "input_ids",
            tuple(input_ids.shape),
        )
        self.context.set_input_shape(
            "attention_mask",
            tuple(attention_mask.shape),
        )

        output_shape = tuple(
            self.context.get_tensor_shape("embeddings")
        )

        output_shape = (batch_size, *output_shape[1:])

        embeddings = torch.empty(
            output_shape,
            dtype=torch.float16,
            device="cuda",
        )

        self.context.set_tensor_address(
            "input_ids",
            input_ids.data_ptr(),
        )
        self.context.set_tensor_address(
            "attention_mask",
            attention_mask.data_ptr(),
        )
        self.context.set_tensor_address(
            "embeddings",
            embeddings.data_ptr(),
        )

        stream = torch.cuda.current_stream()

        success = self.context.execute_async_v3(
            stream_handle=stream.cuda_stream
        )

        if not success:
            raise RuntimeError("TensorRT inference failed")

        return embeddings
