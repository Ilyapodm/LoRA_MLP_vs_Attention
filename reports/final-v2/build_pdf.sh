#!/usr/bin/env bash
set -euo pipefail
REPORT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPORT_OUTPUT="${1:-$REPORT_DIR/output}"
mkdir -p "$REPORT_OUTPUT"
REPORT_OUTPUT="$(cd "$REPORT_OUTPUT" && pwd)"
cd "$REPORT_DIR"
if command -v tectonic >/dev/null 2>&1; then
  REPORT_FLAGS=()
  if [[ "${REPORT_ONLY_CACHED:-0}" == 1 ]]; then REPORT_FLAGS+=(--only-cached); fi
  tectonic "${REPORT_FLAGS[@]}" \
    --bundle https://data1b.fullyjustified.net/tlextras-2022.0r0.tar \
    --keep-logs --outdir "$REPORT_OUTPUT" report.tex
elif command -v xelatex >/dev/null 2>&1; then
  xelatex -interaction=nonstopmode -halt-on-error -output-directory="$REPORT_OUTPUT" report.tex
  xelatex -interaction=nonstopmode -halt-on-error -output-directory="$REPORT_OUTPUT" report.tex
else
  echo "Для сборки нужен Tectonic либо XeLaTeX." >&2
  exit 1
fi
mv -f "$REPORT_OUTPUT/report.pdf" "$REPORT_OUTPUT/lora_final_report.pdf"
