VENV ?= .venv
PYTHON ?= $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
MODE ?= pixel-only
SEED ?= 42
CUTOFF ?= 8
EXTRA_ARGS ?=

.DEFAULT_GOAL := help
.PHONY: help setup verify diag train eval plot plot-overall plot-grouped plot-all checks

help:
	@echo "mixed-domain-robust-overfitting Makefile"
	@echo ""
	@echo "Variables:"
	@echo "  MODE=$(MODE)       Training mode: pixel-only | low-frequency-only | mixed-domain"
	@echo "  SEED=$(SEED)               Random seed (42-46 used in paper)"
	@echo "  CUTOFF=$(CUTOFF)              Top-left DCT mask size"
	@echo "  VENV=$(VENV)          Virtual environment directory"
	@echo "  EXTRA_ARGS='$(EXTRA_ARGS)'         Optional extra CLI flags"
	@echo ""
	@echo "Targets:"
	@echo "  make setup            Create $(VENV) and install requirements.txt"
	@echo "  make verify           Verify Python packages, device, and forward pass"
	@echo "  make diag             Run 1-epoch diagnostic train + eval (MODE, SEED)"
	@echo "  make train            Run full 200-epoch adversarial training (MODE, SEED, CUTOFF)"
	@echo "  make eval             Evaluate all 40 checkpoints with PGD-20 (MODE, SEED, CUTOFF)"
	@echo "  make plot             Plot single-seed eval and training curves (MODE, SEED)"
	@echo "  make plot-overall     Generate 5-seed aggregate curves and summary CSV (MODE)"
	@echo "  make plot-grouped     Plot mixed-domain checkpoints grouped by preceding attack"
	@echo "  make plot-all         Regenerate all per-seed and aggregate plots across all modes"
	@echo "  make checks           Run DCT algebra, clipping-leakage, and PGD-50 diagnostics"

setup:
	python3 -m venv $(VENV)
	$(VENV)/bin/pip install -r requirements.txt

verify:
	$(PYTHON) scripts/verify_setup.py

diag:
	$(PYTHON) scripts/train.py --training-mode $(MODE) --seed $(SEED) --dct-cutoff $(CUTOFF) --diagnostic $(EXTRA_ARGS)
	$(PYTHON) scripts/evaluate.py --training-mode $(MODE) --seed $(SEED) --dct-cutoff $(CUTOFF) --diagnostic $(EXTRA_ARGS)

train:
	$(PYTHON) scripts/train.py --training-mode $(MODE) --seed $(SEED) --dct-cutoff $(CUTOFF) $(EXTRA_ARGS)

eval:
	$(PYTHON) scripts/evaluate.py --training-mode $(MODE) --seed $(SEED) --dct-cutoff $(CUTOFF) $(EXTRA_ARGS)

plot:
	$(PYTHON) scripts/plot_results.py --training-mode $(MODE) --seed $(SEED) $(EXTRA_ARGS)

plot-overall:
	$(PYTHON) scripts/plot_results.py --training-mode $(MODE) --overall $(EXTRA_ARGS)

plot-grouped:
	$(PYTHON) scripts/plot_results.py --training-mode mixed-domain --group-mixed-domain $(EXTRA_ARGS)

plot-all:
	$(PYTHON) scripts/plot_results.py --all-modes $(EXTRA_ARGS)

checks:
	$(PYTHON) scripts/run_report_checks.py $(EXTRA_ARGS)
