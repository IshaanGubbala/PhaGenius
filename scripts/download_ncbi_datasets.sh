#!/usr/bin/env bash
set -euo pipefail

DEST_DIR="${1:-data/raw/bacteria/ncbi}"
shift || true

if command -v datasets >/dev/null 2>&1; then
  DATASETS_CMD="datasets"
elif [[ -x ./datasets ]]; then
  DATASETS_CMD="./datasets"
else
  echo "Error: NCBI datasets CLI not found. Install from:" >&2
  echo "https://ftp.ncbi.nlm.nih.gov/pub/datasets/command-line/v2/" >&2
  exit 1
fi

mkdir -p "${DEST_DIR}"

SPECIES=(
  "Klebsiella pneumoniae"
  "Acinetobacter baumannii"
  "Pseudomonas aeruginosa"
  "Escherichia coli"
)

if [[ "$#" -gt 0 ]]; then
  SPECIES=("$@")
fi

for taxon in "${SPECIES[@]}"; do
  safe_name=$(echo "$taxon" | tr ' ' '_' | tr '/' '_')
  out_zip="${DEST_DIR}/${safe_name}.zip"
  out_dir="${DEST_DIR}/${safe_name}"

  echo "Downloading $taxon..."
  "$DATASETS_CMD" download genome taxon "$taxon" \
    --assembly-level complete \
    --include genome,gff3 \
    --filename "$out_zip"

  mkdir -p "$out_dir"
  unzip -o "$out_zip" -d "$out_dir" >/dev/null
  echo "Saved to $out_dir"

done
