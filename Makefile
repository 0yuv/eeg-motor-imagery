PY ?= python3

.PHONY: data data-eeg baseline within loso cross train test clean

data:
	$(PY) src/bciciv2a.py --subjects 1-9

# Second corpus (PhysioNet eegbci), open access.
data-eeg:
	$(PY) src/eegbci.py --subjects 1-10

baseline:
	$(PY) src/baseline.py --protocol both

within:
	$(PY) src/train.py --protocol within

loso:
	$(PY) src/train.py --protocol loso

train:
	$(PY) src/train.py --protocol both

# Train on 2a, test on eegbci (left/right pair), with the classical reference.
cross:
	$(PY) src/cross_corpus.py --subjects 1-10

test:
	$(PY) -m pytest tests/ -q

clean:
	rm -rf __pycache__ src/__pycache__ tests/__pycache__ .pytest_cache
