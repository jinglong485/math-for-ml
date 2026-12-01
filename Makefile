PYTHON ?= python3

.PHONY: help install grade grade-foundations grade-ml demos demos-foundations demos-ml scores serve clean

help:
	@echo "Available targets:"
	@echo "  make install            Install Python dependencies (requirements.txt)"
	@echo "  make grade              Run both Foundations and ML test suites"
	@echo "  make grade-foundations  Run Foundations tests (pass ARGS='f04 -v' to filter)"
	@echo "  make grade-ml           Run ML tests (pass ARGS='m09 -v' to filter)"
	@echo "  make demos              Run all lab demos (Foundations + ML)"
	@echo "  make demos-foundations  Run Foundations lab demos (pass ARGS='d02' to filter)"
	@echo "  make demos-ml           Run ML lab demos (pass ARGS='d10' to filter)"
	@echo "  make scores             Collect scores into site/data/"
	@echo "  make serve              Collect scores and preview the progress page on :8000"
	@echo "  make clean              Remove generated caches, lab outputs, and site/data"

install:
	$(PYTHON) -m pip install -r requirements.txt

grade: grade-foundations grade-ml

grade-foundations:
	$(PYTHON) foundations/assignments/grade.py $(ARGS)

grade-ml:
	$(PYTHON) ml/assignments/grade.py $(ARGS)

demos: demos-foundations demos-ml

demos-foundations:
	$(PYTHON) foundations/lab/run_demos.py $(ARGS)

demos-ml:
	$(PYTHON) ml/lab/run_demos.py $(ARGS)

scores:
	$(PYTHON) tools/collect_scores.py

serve: scores
	$(PYTHON) -m http.server -d site 8000

clean:
	rm -rf site/data foundations/lab/out foundations/lab/figs ml/lab/out ml/lab/figs
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -prune -exec rm -rf {} +
