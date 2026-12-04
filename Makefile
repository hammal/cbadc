# cbadc developer entry points.
#
# Thin wrappers over scripts/, which hold the actual command definitions and are
# what both CI systems call. Keeping the commands in scripts/ (not here) means
# GitLab CI, GitHub Actions and a developer's shell all run byte-identical
# commands -- see docs/development-workflow.md.

PODMAN ?= podman

.PHONY: help install lint test test-unit test-doctest test-performance test-ngspice test-ngspice-docker test-ngspice-podman test-all docs circuit-docs circuit-docs-view circuit-docs-clean clean

LUALATEX ?= $(shell if command -v lualatex >/dev/null 2>&1; then command -v lualatex; elif test -x /Library/TeX/texbin/lualatex; then echo /Library/TeX/texbin/lualatex; else echo lualatex; fi)
LATEXMK ?= $(shell if command -v latexmk >/dev/null 2>&1; then command -v latexmk; elif test -x /Library/TeX/texbin/latexmk; then echo /Library/TeX/texbin/latexmk; else echo latexmk; fi)
CIRCUIT_DOC_DIR := docs/circuit
CIRCUIT_DOC_BUILD := $(CIRCUIT_DOC_DIR)/build

help:
	@echo "cbadc development targets"
	@echo
	@echo "  make install           uv sync --extra dev --extra delsig"
	@echo "  make lint              ruff check + format --check (read-only)"
	@echo "  make format            ruff format (rewrites files)"
	@echo "  make test              lint + doctests + unit tests (the merge gate)"
	@echo "  make test-unit         full unit suite"
	@echo "  make test-doctest      doctests in src/"
	@echo "  make test-performance  the ngspice bench (alias of test-ngspice)"
	@echo "  make test-ngspice      cbadc against ngspice circuits (needs XSPICE)"
	@echo "  make test-ngspice-docker  the same bench inside the Docker image CI uses"
	@echo "  make test-ngspice-podman  the same bench inside a Podman container"
	@echo "  make docs              build the Sphinx HTML documentation"
	@echo "  make circuit-docs      build the circuit model PDF with LuaLaTeX"
	@echo "  make circuit-docs-view build and open the circuit model PDF"
	@echo "  make circuit-docs-clean remove the circuit model PDF build files"
	@echo "  make clean             remove build artefacts and JUnit reports"

install:
	uv sync --extra dev --extra delsig

lint:
	./scripts/lint

format:
	uv run --extra dev --extra delsig ruff format src tests

test test-all:
	./scripts/test-all

test-unit:
	./scripts/test-unit

test-doctest:
	./scripts/test-doctest

test-performance:
	./scripts/test-performance

test-ngspice:
	./scripts/test-performance ngspice

test-ngspice-docker:
	docker build -t cbadc-ngspice .
	docker run --rm cbadc-ngspice

test-ngspice-podman:
	$(PODMAN) build -t cbadc-ngspice .
	$(PODMAN) run --rm localhost/cbadc-ngspice:latest

docs:
	uv run --all-extras sphinx-build -b html docs/source docs/build/html

circuit-docs:
	test -x "$(LUALATEX)" || (echo "$(LUALATEX) is required; install LuaLaTeX/TeX Live" >&2; exit 1)
	test -x "$(LATEXMK)" || (echo "$(LATEXMK) is required; install latexmk" >&2; exit 1)
	mkdir -p $(CIRCUIT_DOC_BUILD)
	cd $(CIRCUIT_DOC_DIR) && PATH="$$(dirname "$(LUALATEX)"):$$PATH" "$(LATEXMK)" -lualatex -interaction=nonstopmode -halt-on-error -outdir=build frontend-model.tex
	@echo "Built $(CIRCUIT_DOC_BUILD)/frontend-model.pdf"

circuit-docs-view: circuit-docs
	open $(CIRCUIT_DOC_BUILD)/frontend-model.pdf

circuit-docs-clean:
	rm -rf $(CIRCUIT_DOC_BUILD)

clean:
	rm -rf docs/build dist build .pytest_cache .ruff_cache
	rm -rf $(CIRCUIT_DOC_BUILD)
	rm -f pytest-*.xml
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
