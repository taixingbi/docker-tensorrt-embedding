import threading
from pathlib import Path

import tensorrt as trt
import torch

INPUT_IDS = "input_ids"
ATTENTION_MASK = "attention_mask"
EMBEDDINGS = "embeddings"

TRT_TO_TORCH_DTYPE = {
    trt.DataType.FLOAT: torch.float32,
    trt.DataType.HALF: torch.float16,
    trt.DataType.INT32: torch.int32,
    trt.DataType.INT64: torch.int64,
}


class TensorRTEmbeddingRuntime:
    """Thin wrapper around a serialized TensorRT engine.

    A TensorRT execution context is not thread-safe, so inference is
    serialized with a lock. Tokenization still runs in parallel in
    FastAPI's worker threads.
    """

    def __init__(self, engine_path: str) -> None:
        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)

        engine_file = Path(engine_path)
        if not engine_file.is_file():
            raise RuntimeError(
                f"TensorRT engine not found at {engine_path}. "
                "Build it first (see scripts/build_engine.sh)."
            )

        self.engine = runtime.deserialize_cuda_engine(engine_file.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"Unable to deserialize TensorRT engine: {engine_path}")

        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("Unable to create TensorRT execution context")

        tensor_names = {
            self.engine.get_tensor_name(i)
            for i in range(self.engine.num_io_tensors)
        }
        missing = {INPUT_IDS, ATTENTION_MASK, EMBEDDINGS} - tensor_names
        if missing:
            raise RuntimeError(
                f"Engine is missing expected tensors: {sorted(missing)}"
            )

        # Engines built without --outputIOFormats keep the ONNX dtypes even
        # with --fp16 kernels, so query instead of assuming fp16.
        self.input_dtype = TRT_TO_TORCH_DTYPE[
            self.engine.get_tensor_dtype(INPUT_IDS)
        ]
        self.output_dtype = TRT_TO_TORCH_DTYPE[
            self.engine.get_tensor_dtype(EMBEDDINGS)
        ]

        self._lock = threading.Lock()

    def infer(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        input_ids = input_ids.to(
            device="cuda",
            dtype=self.input_dtype,
        ).contiguous()

        attention_mask = attention_mask.to(
            device="cuda",
            dtype=self.input_dtype,
        ).contiguous()

        stream = torch.cuda.current_stream()

        with self._lock:
            self.context.set_input_shape(INPUT_IDS, tuple(input_ids.shape))
            self.context.set_input_shape(
                ATTENTION_MASK, tuple(attention_mask.shape)
            )

            # Fully resolved once input shapes are set (batch included)
            output_shape = tuple(self.context.get_tensor_shape(EMBEDDINGS))

            embeddings = torch.empty(
                output_shape,
                dtype=self.output_dtype,
                device="cuda",
            )

            self.context.set_tensor_address(INPUT_IDS, input_ids.data_ptr())
            self.context.set_tensor_address(
                ATTENTION_MASK, attention_mask.data_ptr()
            )
            self.context.set_tensor_address(EMBEDDINGS, embeddings.data_ptr())

            success = self.context.execute_async_v3(
                stream_handle=stream.cuda_stream
            )
            if not success:
                raise RuntimeError("TensorRT inference failed")

            # Keep the context/buffers owned until the kernel finishes,
            # since the lock is released right after this block.
            stream.synchronize()

        return embeddings
