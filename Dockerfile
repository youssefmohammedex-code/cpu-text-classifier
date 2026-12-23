# The API with the int8 ONNX model: no PyTorch in the image.
#   docker build -t news-topic-api .
#   docker run -p 8000:8000 news-topic-api
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/models/minilm-onnx MODEL_FILE=model.int8.onnx

WORKDIR /app
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY textclf/__init__.py textclf/predictor.py textclf/
COPY api/ api/
COPY models/minilm-onnx/model.int8.onnx models/minilm-onnx/tokenizer.json models/minilm-onnx/labels.json \
     models/minilm-onnx/newscheck.npz models/minilm-onnx/

RUN useradd --create-home --uid 1000 app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
