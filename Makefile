install:
	pip install -e .

dev:
	pip install -e ".[dev]"

test:
	pytest

test-fast:
	pytest -m "not slow and not online"

coverage:
	pytest --cov --cov-report=term-missing

lint:
	ruff check src tests main.py

format:
	black src tests

build:
	python -m build

clean:
	find . -type d -name "__pycache__" -exec rm -r {} +
	find . -type f -name "*.pyc" -delete
	rm -rf build dist src/*.egg-info .pytest_cache .coverage

notebook:
	jupyter lab

test-online:
	pytest -m online
