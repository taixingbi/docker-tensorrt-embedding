# TensorRT embeddings (Docker)

OpenAI-compatible embeddings on port **8001** (`/v1/embeddings`), served by a
lightweight FastAPI app running a **TensorRT FP16 engine**, with
`BAAI/bge-small-en-v1.5` by default.

Unlike the previous vLLM-based setup, TensorRT only does model inference, so
this repo ships its own API server:

```
POST /v1/embeddings
        ↓
Hugging Face tokenizer on CPU
        ↓
input_ids + attention_mask
        ↓
TensorRT FP16 engine on GPU
        ↓
pooling + L2 normalization (baked into the engine)
        ↓
OpenAI-compatible response
```

## Repository layout

```
docker-tensorrt-embedding/
├── app/
│   ├── main.py              # OpenAI-compatible API (FastAPI)
│   ├── runtime.py           # TensorRT execution
│   └── schemas.py           # Request/response models
├── scripts/
│   ├── export_onnx.py       # HF model → ONNX (pooling + L2 norm baked in)
│   └── build_engine.sh      # ONNX → model.plan via trtexec
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## Build the engine (one-time, on the GPU host)

The TensorRT engine must be built before starting the server. Engines are
GPU-architecture-specific, so build on the same GPU you will serve from.

```bash
# 1. Build the image (contains trtexec + torch + transformers)
docker compose build

# 2. Export ONNX and build the FP16 engine into ./models
docker compose run --rm tensorrt-embedding \
  bash -c "python3 scripts/export_onnx.py --model-id BAAI/bge-small-en-v1.5 --output /models/model.onnx \
           && scripts/build_engine.sh /models/model.onnx /models/model.plan"
```

Pipeline: Hugging Face → PyTorch wrapper → ONNX → `trtexec` → `model.plan`.
`export_onnx.py` also verifies the ONNX output against PyTorch (skip with
`--skip-verify`).

Engine shape profile (see `scripts/build_engine.sh`, overridable via
`MAX_BATCH_SIZE`, `MAX_LENGTH`, `OPT_BATCH_SIZE`, `OPT_LENGTH`,
`WORKSPACE_MB` env vars):

- min: batch 1 × seq 8
- opt: batch 8 × seq 128
- max: batch 32 × seq 512

## Run the server (Compose)

Requires NVIDIA Container Toolkit.

```bash
docker compose up -d
```

Optional: create a `.env` in the repo root with `EMBED_MODEL` if you want a
different model (you must rebuild the engine to match). Tokenizer files are
cached in the Compose volume `hf-cache`; the engine lives in `./models`.

## Try embeddings

```bash
curl http://127.0.0.1:8001/v1/embeddings \
  -H "Content-Type: application/json" \
  -d '{
    "model": "BAAI/bge-small-en-v1.5",
    "input": ["hello world", "TensorRT embedding"]
  }'
```

`encoding_format` is supported like the OpenAI API: `"float"` (default)
returns plain lists, `"base64"` returns base64-encoded float32 buffers
(what official OpenAI SDKs request by default).

Health check (also wired up as the Docker `HEALTHCHECK`):

```bash
curl http://127.0.0.1:8001/health
```

## Publish image (GitHub Actions)

On push to `main` or manual **workflow_dispatch**,
`.github/workflows/docker-push.yml` builds the Dockerfile and pushes:

- `<dockerhub_user>/docker-tensorrt-embedding-v1:latest`
- `<dockerhub_user>/docker-tensorrt-embedding-v1:<git_sha>`

Repository secrets: `DOCKERHUB_USERNAME`, `DOCKERHUB_TOKEN`.

## Pull image and run docker

```bash
# pull image
docker pull taixingbi/docker-tensorrt-embedding-v1:latest

# remove container
docker rm -f tensorrt-embedding

# run container (mount a directory containing model.plan)
docker run -d \
  --name tensorrt-embedding \
  --restart unless-stopped \
  --gpus all \
  --ipc host \
  -p 8001:8001 \
  -v "$(pwd)/models:/models" \
  -e MODEL_ID=BAAI/bge-small-en-v1.5 \
  -e ENGINE_PATH=/models/model.plan \
  taixingbi/docker-tensorrt-embedding-v1:latest

docker logs --tail 500 -f tensorrt-embedding
```

## Configuration

| Env var          | Default                   | Purpose                          |
| ---------------- | ------------------------- | -------------------------------- |
| `MODEL_ID`       | `BAAI/bge-small-en-v1.5`  | Tokenizer + reported model name  |
| `ENGINE_PATH`    | `/models/model.plan`      | TensorRT engine file             |
| `MAX_BATCH_SIZE` | `32`                      | Max texts per request            |
| `MAX_LENGTH`     | `512`                     | Tokenizer truncation length      |

## Scope (v1)

Deliberately minimal:

- one model, one GPU, FP16
- synchronous inference
- batch ≤ 32, sequence ≤ 512
- no dynamic batching

## Note

```bash
# rm docker image and container
docker rm -f tensorrt-embedding && docker rmi -f taixingbi/docker-tensorrt-embedding-v1:latest
```
