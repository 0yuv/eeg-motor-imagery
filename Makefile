PY ?= python3

.PHONY: data baseline within loso train test clean

data:
	$(PY) src/bciciv2a.py --subjects 1-9

baseline:
	$(PY) src/baseline.py --protocol both

within:
	$(PY) src/train.py --protocol within

loso:
	$(PY) src/train.py --protocol loso

train:
	$(PY) src/train.py --protocol both

test:
	$(PY) -m pytest tests/ -q

clean:
	rm -rf __pycache__ src/__pycache__ tests/__pycache__ .pytest_cache
