# Small image for free hosting (Render free = 512 MB RAM). No PyTorch: search runs on an int8 ONNX model.
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# bge-base-en-v1.5 quantized to int8 (110 MB), too big for GitHub, so it is fetched at build time.
ARG MODEL_URL=https://huggingface.co/bzbzbbbz/bge-base-en-v1.5-int8-onnx/resolve/main
ADD ${MODEL_URL}/model_int8.onnx /app/model/model_int8.onnx
ADD ${MODEL_URL}/tokenizer.json /app/model/tokenizer.json
COPY server.py embedder.py index.html ./
# The Q&A data is downloaded from a private Hugging Face repo when the server starts (needs HF_TOKEN).
# Set ANTHROPIC_API_KEY, ACCESS_CODE etc. in the host's dashboard. Never bake the key into the image.
ENV HOST=0.0.0.0 PORT=10000 MALLOC_ARENA_MAX=2 PYTHONUNBUFFERED=1
EXPOSE 10000
CMD ["python", "server.py"]
