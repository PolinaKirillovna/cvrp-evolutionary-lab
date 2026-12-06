# Команды воспроизведения работы: от установки окружения до сборки отчёта.
# Используйте PYTHON=..., чтобы указать интерпретатор окружения cvrp-lab.

PYTHON ?= /opt/anaconda3/envs/cvrp-lab/bin/python
LATEXMK ?= latexmk

.PHONY: setup lint test smoke tune experiments analysis report-assets report all clean-report

setup:
	$(PYTHON) -m pip install -e vendor/cvrp-course
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m ruff format --check src tests scripts
	$(PYTHON) -m pyright src
	$(PYTHON) scripts/check_no_leading_underscore.py

test:
	$(PYTHON) -m pytest

smoke:
	$(PYTHON) -m cvrp_lab smoke

tune:
	$(PYTHON) -m cvrp_lab tune

experiments:
	$(PYTHON) -m cvrp_lab run

analysis:
	$(PYTHON) -m cvrp_lab analyze

report-assets: analysis

report:
	$(PYTHON) scripts/check_report_numbers.py
	mkdir -p report/build
	cd report && $(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error -outdir=build report.tex
	cp report/build/report.pdf report.pdf

all: setup lint test tune experiments analysis report
	@echo "Полный прогон занимает несколько часов; детали в docs/reproducibility.md"
