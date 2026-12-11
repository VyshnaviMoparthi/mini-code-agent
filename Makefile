.PHONY: install lint format typecheck test eval-oracle eval check

install:
	pip install -e ".[dev,wandb]"

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check --fix .

typecheck:
	mypy src

test:
	pytest --cov --cov-report=term-missing

eval-oracle:
	minicode eval --model oracle --min-solve-rate 1.0

eval:
	minicode eval --wandb-project minicode-evals

check: lint typecheck test eval-oracle
