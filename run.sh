#!/usr/bin/env bash
# =============================================================================
# run.sh – Build and run the CUDA NPP Image Processing Pipeline
# =============================================================================
set -euo pipefail

# ---------------------------------------------------------------------------
# Config (override via environment variables)
# ---------------------------------------------------------------------------
INPUT_DIR="${INPUT_DIR:-images}"
OUTPUT_DIR="${OUTPUT_DIR:-output}"
BLUR_RADIUS="${BLUR_RADIUS:-5}"
BINARY="./cuda_img_proc"

# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
if ! command -v nvcc &>/dev/null; then
  echo "[ERROR] nvcc not found. Please install the CUDA Toolkit."
  exit 1
fi

if [ ! -f "$BINARY" ]; then
  echo "[INFO] Binary not found – building first..."
  make all
fi

if [ ! -d "$INPUT_DIR" ] || [ -z "$(ls -A "$INPUT_DIR" 2>/dev/null)" ]; then
  echo "[WARN] Input directory '$INPUT_DIR' is empty or missing."
  echo "       Generating synthetic test images with Python..."
  python3 scripts/generate_test_images.py --output "$INPUT_DIR" --count 20
fi

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
mkdir -p "$OUTPUT_DIR"

echo "============================================================"
echo " CUDA NPP Image Processing Pipeline"
echo "  Input  : $INPUT_DIR"
echo "  Output : $OUTPUT_DIR"
echo "  Blur   : radius=$BLUR_RADIUS"
echo "============================================================"

"$BINARY" \
  --input  "$INPUT_DIR"  \
  --output "$OUTPUT_DIR" \
  --blur-radius "$BLUR_RADIUS" \
  --verbose

echo ""
echo "Results are in: $OUTPUT_DIR"
echo "Done."
