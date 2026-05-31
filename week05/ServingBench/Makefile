# Week05 ServingBench — convenience wrapper around the Python harness.
# Targets are thin; the source of truth is configs/*.yaml + harness/*.py.

PYTHON      ?= python3
ENGINE      ?= vllm                       # vllm | sglang
CONFIG      ?= configs/low_latency.yaml
REPEATS     ?= 3
RESULT_DIR  ?= results/raw
CSV         ?= results/benchmark_results.csv

.DEFAULT_GOAL := help

.PHONY: help setup serve-vllm serve-sglang bench bench-all smoke report datasets check clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "Examples:"
	@echo "  make setup"
	@echo "  make serve-vllm                       # start vLLM OpenAI server"
	@echo "  make bench CONFIG=configs/high_throughput.yaml"
	@echo "  make smoke                            # run short real checks for all 5 workload shapes"
	@echo "  make bench-all                        # run all 5 scenarios"
	@echo "  make report                           # aggregate raw JSON -> CSV + md table"

setup: ## Install harness deps (pyyaml/tabulate). vLLM/SGLang installed separately.
	$(PYTHON) -m pip install -r requirements.txt

serve-vllm: ## Launch vLLM OpenAI-compatible server (see scripts/serve_vllm.sh)
	bash scripts/serve_vllm.sh

serve-sglang: ## Launch SGLang OpenAI-compatible server (see scripts/serve_sglang.sh)
	bash scripts/serve_sglang.sh

datasets: ## Generate custom shared-prefix / long-context prompt JSONL
	$(PYTHON) -m harness.datasets --all --out-dir datasets

bench: ## Run one scenario: make bench CONFIG=configs/<scenario>.yaml
	$(PYTHON) -m harness.run_benchmark --config $(CONFIG) --engine $(ENGINE) --repeats $(REPEATS) --result-dir $(RESULT_DIR)

bench-all: ## Run all five required scenarios in sequence
	@for c in low_latency high_throughput long_context shared_prefix; do \
		echo "=== $$c ==="; \
		$(PYTHON) -m harness.run_benchmark --config configs/$$c.yaml --engine $(ENGINE) --repeats $(REPEATS) --result-dir $(RESULT_DIR) || exit 1; \
	done
	@if [ "$(ENGINE)" = "vllm" ]; then \
		echo "=== batching_compare ==="; \
		$(PYTHON) -m harness.run_benchmark --config configs/batching_compare.yaml --engine vllm --repeats $(REPEATS) --result-dir $(RESULT_DIR); \
	else \
		echo "=== batching_compare skipped: static baseline uses vllm bench throughput ==="; \
	fi

smoke: ## Run reduced real benchmarks for all five workload shapes
	@for c in smoke_low_latency smoke_high_throughput smoke_long_context smoke_shared_prefix; do \
		echo "=== $$c ==="; \
		$(PYTHON) -m harness.run_benchmark --config configs/$$c.yaml --engine $(ENGINE) --repeats 1 --result-dir $(RESULT_DIR) || exit 1; \
	done
	@if [ "$(ENGINE)" = "vllm" ]; then \
		echo "=== smoke_batching_compare ==="; \
		$(PYTHON) -m harness.run_benchmark --config configs/smoke_batching_compare.yaml --engine vllm --repeats 1 --result-dir $(RESULT_DIR); \
	else \
		echo "=== smoke_batching_compare skipped: static baseline uses vllm bench throughput ==="; \
	fi

report: ## Aggregate results/raw/*.json into the CSV and print a markdown table
	$(PYTHON) -m harness.summarize --result-dir $(RESULT_DIR) --csv $(CSV)

check: ## Offline self-check: resolve every config into the real benchmark argv (no server)
	@for c in configs/*.yaml; do \
		echo "=== $$c ==="; \
		$(PYTHON) -m harness.run_benchmark --config $$c --repeats 1 --dry-run || exit 1; \
	done

clean: ## Remove generated datasets and __pycache__ (keeps results/)
	rm -rf datasets __pycache__ harness/__pycache__ *.log logs
