FROM nvcr.io/nvidia/tensorrt:26.06-py3

WORKDIR /app

COPY requirements.txt /app/requirements.txt

RUN python3 -m pip install --no-cache-dir -r /app/requirements.txt

COPY app /app/app
COPY scripts /app/scripts

ENV MODEL_ID=BAAI/bge-small-en-v1.5
ENV ENGINE_PATH=/models/model.plan
ENV MAX_BATCH_SIZE=32
ENV MAX_LENGTH=512

EXPOSE 8001

CMD ["python3", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
