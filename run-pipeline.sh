#!/bin/bash

SECONDS=0
print_total_time() {
    local elapsed_seconds=$SECONDS
    printf 'Total time: %02d:%02d:%02d\n' \
        "$((elapsed_seconds / 3600))" \
        "$(((elapsed_seconds % 3600) / 60))" \
        "$((elapsed_seconds % 60))"
}
trap print_total_time EXIT

# ── Configuration ────────────────────────────────────────────────
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="${ROOT_DIR:-/home/fernando/projects/stick/f6/N8}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR%/}-pipeline-output-FBFE}"
EXTRACT_SCRIPT="${EXTRACT_SCRIPT:-$SCRIPT_DIR/finite-ext/0extractPosConn.py}"
EQUILIBRATION_SCRIPT="${EQUILIBRATION_SCRIPT:-$SCRIPT_DIR/finite-ext/1equilibration-gpu.py}"
PYTHON="${PYTHON:-python3}"
# ────────────────────────────────────────────────────────────────

for required_path in "$ROOT_DIR" "$EXTRACT_SCRIPT" "$EQUILIBRATION_SCRIPT"; do
    if [ ! -e "$required_path" ]; then
        echo "ERROR: required path does not exist: $required_path" >&2
        exit 1
    fi
done

ROOT_DIR="$(cd -- "$ROOT_DIR" && pwd -P)"
EXTRACT_SCRIPT="$(realpath -- "$EXTRACT_SCRIPT")"
EQUILIBRATION_SCRIPT="$(realpath -- "$EQUILIBRATION_SCRIPT")"
mapfile -d '' -t bfm_files < <(find "$ROOT_DIR" -type f -name "LastConfig.bfm" -print0 | sort -z)
if [ "${#bfm_files[@]}" -eq 0 ]; then
    echo "ERROR: no LastConfig.bfm files found under $ROOT_DIR" >&2
    exit 1
fi

mkdir -p "$OUTPUT_ROOT" || { echo "ERROR: cannot create output root $OUTPUT_ROOT" >&2; exit 1; }
OUTPUT_ROOT="$(cd -- "$OUTPUT_ROOT" && pwd -P)"

for bfm_file in "${bfm_files[@]}"; do

    bfm_dir="$(dirname "$bfm_file")"
    relative_dir="${bfm_dir#"$ROOT_DIR"/}"
    if [ "$bfm_dir" = "$ROOT_DIR" ]; then
        relative_dir="."
    fi
    run_dir="$OUTPUT_ROOT/$relative_dir"

    echo "──────────────────────────────────────────"
    echo "Processing: $bfm_file"
    echo "Isolated output: $run_dir"

    mkdir -p "$run_dir" || { echo "ERROR: cannot create $run_dir, skipping."; continue; }

    # Step 1 — prepare input
    echo "  Running $EXTRACT_SCRIPT ..."
    "$PYTHON" -u "$EXTRACT_SCRIPT" "$bfm_file" --output-dir "$run_dir"
    if [ $? -ne 0 ]; then
        echo "  ERROR: extraction failed for $bfm_file, skipping equilibration."
        continue
    fi

    # Step 2 — run equilibration with all inputs and outputs in the isolated directory
    echo "  Running $EQUILIBRATION_SCRIPT ..."
    (
        cd "$run_dir" &&
        BFM_DATA_DIR="$run_dir" "$PYTHON" -u "$EQUILIBRATION_SCRIPT"
    )
    if [ $? -ne 0 ]; then
        echo "  ERROR: equilibration failed for $bfm_file"
    fi

done

echo "══════════════════════════════════════════"
echo "All done."