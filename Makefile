# Efficient Adaptive Retrieval — common tasks.
# Override the interpreter with: make test PYTHON=python3
PYTHON ?= .venv/bin/python
PIP ?= .venv/bin/pip

.PHONY: help venv install install-neural install-neural-onnx test lint \
        synthetic beir neural cross extended demo figures docker all clean

help:
	@echo "make venv              create .venv"
	@echo "make install           install package + dev/figures extras"
	@echo "make install-neural-onnx  lightweight MiniLM backend (ONNX, no PyTorch)"
	@echo "make install-neural    sentence-transformers backend (pulls PyTorch)"
	@echo "make test              run the test suite"
	@echo "make lint              ruff check"
	@echo "make synthetic         synthetic prototype evaluation"
	@echo "make beir              BEIR SciFact, LSA dense stage"
	@echo "make neural            BEIR SciFact, MiniLM dense stage"
	@echo "make cross             SciFact+NFCorpus, LSA/MiniLM/bge, calibrated routing, profiling"
	@echo "make extended          Study 5: +ArguAna, reranking, ablations, Pareto"
	@echo "make demo              offline demo on a built-in corpus"
	@echo "make docker            build the Docker image (default CMD runs tests)"
	@echo "make figures           render figures from results/*.json"
	@echo "make all               synthetic + beir + neural + figures + test"

venv:
	python3 -m venv .venv

install: venv
	$(PIP) install -e ".[dev,figures]"

install-neural-onnx: venv
	$(PIP) install -e ".[neural-onnx]"

install-neural: venv
	$(PIP) install -e ".[neural]"

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check src tests evaluate_neural.py evaluate_cross_dataset.py evaluate_extended.py

synthetic:
	$(PYTHON) evaluate.py

beir:
	$(PYTHON) evaluate_real.py

neural:
	$(PYTHON) evaluate_neural.py

cross:
	$(PYTHON) evaluate_cross_dataset.py

extended:
	$(PYTHON) evaluate_extended.py

demo:
	$(PYTHON) -m efficient_adaptive_retrieval demo

docker:
	docker build -t efficient-adaptive-retrieval .

figures:
	$(PYTHON) -m efficient_adaptive_retrieval figures

all: synthetic beir neural cross extended figures test

clean:
	rm -rf .pytest_cache build dist *.egg-info src/*.egg-info
	find . -name __pycache__ -type d -not -path "./.venv/*" -exec rm -rf {} +
