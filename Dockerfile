# Efficient Adaptive Retrieval -- reproducible experiment image.
# Build:  docker build -t efficient-adaptive-retrieval .
# Test:   docker run --rm efficient-adaptive-retrieval
# Study 5 (downloads BEIR data + model weights at run time):
#         docker run --rm -v "$PWD/results:/app/results" \
#             efficient-adaptive-retrieval adaptive-retrieval extended
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first for layer caching. The neural-onnx extra runs
# MiniLM/bge via ONNX Runtime (no PyTorch); figures adds matplotlib.
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
COPY adaptive_retrieval.py beir_real.py evaluate.py evaluate_real.py \
     evaluate_neural.py evaluate_cross_dataset.py evaluate_extended.py \
     config.example.toml ./
RUN pip install ".[dev,figures,neural-onnx]"

COPY tests ./tests
COPY results ./results
COPY Makefile CHANGELOG.md CONTRIBUTING.md ./
COPY docs ./docs
COPY examples ./examples

# Run as a non-root user; data/ and results/ must stay writable for runs
# that download datasets/models and write result files.
RUN useradd --create-home appuser \
    && mkdir -p data results \
    && chown -R appuser:appuser /app
USER appuser

# Default: the offline test suite (no network, no model download).
CMD ["python", "-m", "pytest", "-q"]
