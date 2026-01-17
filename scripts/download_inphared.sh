#!/usr/bin/env bash
set -euo pipefail

VERSION="${1:-1Jul2024}"
BASE_URL="https://millardlab.org/inphared"
DEST_DIR="${2:-data/raw/phages/inphared}"

mkdir -p "${DEST_DIR}"

cd "${DEST_DIR}"

fetch() {
  local url="$1"
  if command -v curl >/dev/null 2>&1; then
    curl -L -O "$url"
  elif command -v wget >/dev/null 2>&1; then
    wget "$url"
  else
    echo "Error: curl or wget is required." >&2
    exit 1
  fi
}

fetch "${BASE_URL}/${VERSION}_data.tsv"
fetch "${BASE_URL}/${VERSION}_phages_downloaded_from_genbank.gb.gz"
fetch "${BASE_URL}/${VERSION}_vConTACT2_proteins.faa"

if [[ -f "${VERSION}_phages_downloaded_from_genbank.gb.gz" ]]; then
  gunzip -f "${VERSION}_phages_downloaded_from_genbank.gb.gz"
fi

echo "Downloaded INPHARED ${VERSION} to ${DEST_DIR}"
