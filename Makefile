.PHONY: pipeline smoke test lint format clean

pipeline:
	python scripts/run_all.py

smoke:
	python scripts/run_all.py --smoke

test:
	pytest -q

lint:
	ruff check .

format:
	ruff format .

clean:
	rm -rf artifacts/onnx artifacts/logs artifacts/smoke .pytest_cache .ruff_cache
