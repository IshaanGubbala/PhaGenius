#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 2 ]]; then
  echo "Usage: $0 <bacteria_fasta> <output_dir>" >&2
  exit 1
fi

BACTERIA_FASTA="$1"
OUTPUT_DIR="$2"

PROKKA_BIN="prokka"
if [[ -x "tools/prokka/bin/prokka" ]]; then
  PROKKA_BIN="tools/prokka/bin/prokka"
fi

mkdir -p "$OUTPUT_DIR"

name=$(basename "$BACTERIA_FASTA")
name=${name%.*}

"$PROKKA_BIN" --outdir "$OUTPUT_DIR" \
  --prefix "$name" \
  --kingdom Bacteria \
  --cpus 8 \
  "$BACTERIA_FASTA"
