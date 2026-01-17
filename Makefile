.PHONY: init download_inphared download_ncbi interactions_template validate_interactions

DATA_DIR := data
RAW_DIR := $(DATA_DIR)/raw

init:
	mkdir -p $(RAW_DIR)/phages $(RAW_DIR)/bacteria $(RAW_DIR)/interactions outputs

download_inphared: init
	./scripts/download_inphared.sh

download_ncbi: init
	./scripts/download_ncbi_datasets.sh

interactions_template:
	./scripts/interaction_cli.py --template templates/interaction_template.csv

validate_interactions:
	@if [ -z "$(FILE)" ]; then \
		echo "Usage: make validate_interactions FILE=path/to/interactions.csv"; \
		exit 1; \
	fi
	./scripts/interaction_cli.py --input $(FILE) --summary
