.PHONY: install install-dev lint format type-check test test-cov clean train evaluate backtest tensorboard mlflow dashboard docker-build docker-up docker-down help

# ============================================================================
# Configuration
# ============================================================================
PYTHON := python3
PIP := $(PYTHON) -m pip
PYTEST := $(PYTHON) -m pytest
PROJECT_NAME := trading_agent
SRC_DIR := src/$(PROJECT_NAME)
TESTS_DIR := tests

# Default configuration file
CONFIG ?= configs/default.yaml
MODEL ?= models/ppo_trading_agent.zip

# ============================================================================
# Installation
# ============================================================================
install:  ## Install package in production mode
	$(PIP) install -e .

install-dev:  ## Install package with development dependencies
	$(PIP) install -e ".[dev]"
	pre-commit install

# ============================================================================
# Code Quality
# ============================================================================
lint:  ## Run linting (ruff)
	$(PYTHON) -m ruff check $(SRC_DIR) $(TESTS_DIR) scripts/
	$(PYTHON) -m ruff format --check $(SRC_DIR) $(TESTS_DIR) scripts/

format:  ## Format code (ruff + black)
	$(PYTHON) -m ruff check --fix $(SRC_DIR) $(TESTS_DIR) scripts/
	$(PYTHON) -m ruff format $(SRC_DIR) $(TESTS_DIR) scripts/
	$(PYTHON) -m black $(SRC_DIR) $(TESTS_DIR) scripts/

type-check:  ## Run type checking (mypy)
	$(PYTHON) -m mypy $(SRC_DIR)

check: lint type-check  ## Run all code quality checks

# ============================================================================
# Testing
# ============================================================================
test:  ## Run tests
	$(PYTEST) $(TESTS_DIR) -v

test-cov:  ## Run tests with coverage report
	$(PYTEST) $(TESTS_DIR) --cov=$(SRC_DIR) --cov-report=html --cov-report=term-missing

test-fast:  ## Run fast tests only (exclude slow/integration)
	$(PYTEST) $(TESTS_DIR) -v -m "not slow and not integration"

# ============================================================================
# Training & Evaluation
# ============================================================================
train:  ## Train the PPO agent
	$(PYTHON) scripts/train.py --config $(CONFIG)

train-hpo:  ## Run hyperparameter optimization
	$(PYTHON) scripts/train.py --config $(CONFIG) --hpo

evaluate:  ## Evaluate a trained model
	$(PYTHON) scripts/evaluate.py --model $(MODEL) --config $(CONFIG)

backtest:  ## Run backtesting on a trained model
	$(PYTHON) scripts/backtest.py --model $(MODEL) --config $(CONFIG)

# ============================================================================
# MLOps & Monitoring
# ============================================================================
tensorboard:  ## Launch TensorBoard
	tensorboard --logdir logs/tensorboard --port 6006

mlflow:  ## Launch MLflow UI
	mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

dashboard:  ## Launch Streamlit Dashboard
	$(PYTHON) -m streamlit run app/dashboard.py --server.port 8501

# ============================================================================
# Docker
# ============================================================================
docker-build:  ## Build Docker images
	docker-compose build

docker-up:  ## Start all services
	docker-compose up -d

docker-down:  ## Stop all services
	docker-compose down

docker-logs:  ## View service logs
	docker-compose logs -f

docker-train:  ## Run training in Docker
	docker-compose run --rm training python scripts/train.py --config $(CONFIG)

# ============================================================================
# Data
# ============================================================================
fetch-data:  ## Fetch historical data
	$(PYTHON) scripts/fetch_data.py --config $(CONFIG)

# ============================================================================
# Cleanup
# ============================================================================
clean:  ## Clean build artifacts
	rm -rf build/
	rm -rf dist/
	rm -rf *.egg-info
	rm -rf .pytest_cache/
	rm -rf .mypy_cache/
	rm -rf .ruff_cache/
	rm -rf htmlcov/
	rm -rf .coverage
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete

clean-data:  ## Clean cached data (use with caution)
	rm -rf data/processed/*
	rm -rf data/raw/*

clean-models:  ## Clean saved models (use with caution)
	rm -rf models/*
	rm -rf logs/*

clean-all: clean clean-data clean-models  ## Clean everything

# ============================================================================
# Help
# ============================================================================
help:  ## Show this help message
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

# Default target
.DEFAULT_GOAL := help
