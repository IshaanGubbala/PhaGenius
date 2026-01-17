#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 2 ]]; then
  echo "Usage: $0 <phage_fasta> <output_dir> [pharokka_db]" >&2
  exit 1
fi

PHAGE_FASTA="$1"
OUTPUT_DIR="$2"
PHAROKKA_DB="${3:-pharokka_db}"

mkdir -p "$OUTPUT_DIR"

pharokka.py -i "$PHAGE_FASTA" -o "$OUTPUT_DIR" -d "$PHAROKKA_DB" -t 8
