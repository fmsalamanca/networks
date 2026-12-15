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
ROOT_DIR="${ROOT_DIR:-/home/fernando/projects/stick}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${ROOT_DIR%/}-pipeline-output-FBFE}"
RBO_OUTPUT_ROOT="${RBO_OUTPUT_ROOT:-${ROOT_DIR%/}-pipeline-output-RBO}"
EXTRACT_SCRIPT="${EXTRACT_SCRIPT:-$SCRIPT_DIR/finite-ext/0extractPosConn.py}"
EQUILIBRATION_SCRIPT="${EQUILIBRATION_SCRIPT:-$SCRIPT_DIR/finite-ext/1equilibration-gpu.py}"
RBO_SCRIPT="${RBO_SCRIPT:-$SCRIPT_DIR/exc-vol/rbo.py}"
RUN_EXTRACT_AND_EQUILIBRATE="${RUN_EXTRACT_AND_EQUILIBRATE:-false}"
CHAIN_LENGTH="${CHAIN_LENGTH:-}"
PYTHON="${PYTHON:-python3}"
# ────────────────────────────────────────────────────────────────

for required_path in "$ROOT_DIR" "$RBO_SCRIPT"; do
    if [ ! -e "$required_path" ]; then
        echo "ERROR: required path does not exist: $required_path" >&2
        exit 1
    fi
done

case "$RUN_EXTRACT_AND_EQUILIBRATE" in
    true|false) ;;
    *)
        echo "ERROR: RUN_EXTRACT_AND_EQUILIBRATE must be true or false." >&2
        exit 1
        ;;
esac

if [ "$RUN_EXTRACT_AND_EQUILIBRATE" = true ]; then
    for required_path in "$EXTRACT_SCRIPT" "$EQUILIBRATION_SCRIPT"; do
        if [ ! -e "$required_path" ]; then
            echo "ERROR: required path does not exist: $required_path" >&2
            exit 1
        fi
    done
fi

ROOT_DIR="$(cd -- "$ROOT_DIR" && pwd -P)"
RBO_SCRIPT="$(realpath -- "$RBO_SCRIPT")"
if [ "$RUN_EXTRACT_AND_EQUILIBRATE" = true ]; then
    EXTRACT_SCRIPT="$(realpath -- "$EXTRACT_SCRIPT")"
    EQUILIBRATION_SCRIPT="$(realpath -- "$EQUILIBRATION_SCRIPT")"
fi

if [ -n "$CHAIN_LENGTH" ] &&
    { ! [[ "$CHAIN_LENGTH" =~ ^[0-9]+$ ]] || [ "$CHAIN_LENGTH" -lt 2 ]; }; then
    echo "ERROR: CHAIN_LENGTH must be an integer of at least 2." >&2
    exit 1
fi

infer_chain_length() {
    local directory="$1"
    local name parent
    while :; do
        name="${directory##*/}"
        if [[ "$name" =~ ^N([0-9]+)$ ]]; then
            printf '%s\n' "${BASH_REMATCH[1]}"
            return 0
        fi
        if [ "$directory" = "$ROOT_DIR" ]; then
            break
        fi
        parent="$(dirname -- "$directory")"
        if [ "$parent" = "$directory" ]; then
            break
        fi
        directory="$parent"
    done
    return 1
}

mapfile -d '' -t bfm_files < <(find "$ROOT_DIR" -type f -name "LastConfig.bfm" -print0 | sort -z)
if [ "${#bfm_files[@]}" -eq 0 ]; then
    echo "ERROR: no LastConfig.bfm files found under $ROOT_DIR" >&2
    exit 1
fi

mkdir -p "$RBO_OUTPUT_ROOT" || { echo "ERROR: cannot create RBO output root $RBO_OUTPUT_ROOT" >&2; exit 1; }
RBO_OUTPUT_ROOT="$(cd -- "$RBO_OUTPUT_ROOT" && pwd -P)"
if [ "$RUN_EXTRACT_AND_EQUILIBRATE" = true ]; then
    mkdir -p "$OUTPUT_ROOT" || { echo "ERROR: cannot create output root $OUTPUT_ROOT" >&2; exit 1; }
    OUTPUT_ROOT="$(cd -- "$OUTPUT_ROOT" && pwd -P)"
fi

pipeline_failed=0
for bfm_file in "${bfm_files[@]}"; do

    bfm_dir="$(dirname "$bfm_file")"
    relative_dir="${bfm_dir#"$ROOT_DIR"/}"
    if [ "$bfm_dir" = "$ROOT_DIR" ]; then
        relative_dir="."
    fi
    rbo_run_dir="$RBO_OUTPUT_ROOT/$relative_dir"
    avpos_file="$bfm_dir/avpos.dat"
    if [ -n "$CHAIN_LENGTH" ]; then
        run_chain_length="$CHAIN_LENGTH"
    elif ! run_chain_length="$(infer_chain_length "$bfm_dir")"; then
        echo "  ERROR: could not infer chain length from $bfm_dir; set CHAIN_LENGTH." >&2
        pipeline_failed=1
        continue
    fi

    echo "──────────────────────────────────────────"
    echo "Processing: $bfm_file"
    echo "RBO output: $rbo_run_dir"

    if ! mkdir -p "$rbo_run_dir"; then
        echo "ERROR: cannot create $rbo_run_dir, skipping RBO." >&2
        pipeline_failed=1
        continue
    fi

    if [ "$RUN_EXTRACT_AND_EQUILIBRATE" = true ]; then
        run_dir="$OUTPUT_ROOT/$relative_dir"
        echo "  FBFE output: $run_dir"
        if ! mkdir -p "$run_dir"; then
            echo "ERROR: cannot create $run_dir, skipping extraction and equilibration." >&2
            pipeline_failed=1
        else
            echo "  Running $EXTRACT_SCRIPT ..."
            if ! "$PYTHON" -u "$EXTRACT_SCRIPT" "$bfm_file" --output-dir "$run_dir"; then
                echo "  ERROR: extraction failed for $bfm_file, skipping equilibration." >&2
                pipeline_failed=1
            else
                echo "  Running $EQUILIBRATION_SCRIPT ..."
                if ! (
                    cd "$run_dir" &&
                    BFM_DATA_DIR="$run_dir" "$PYTHON" -u "$EQUILIBRATION_SCRIPT"
                ); then
                    echo "  ERROR: equilibration failed for $bfm_file" >&2
                    pipeline_failed=1
                fi
            fi
        fi
    fi

    if [ ! -f "$avpos_file" ]; then
        echo "  ERROR: avpos.dat not found beside $bfm_file: $avpos_file" >&2
        pipeline_failed=1
        continue
    fi

    echo "  Running RBO analysis ..."
    if ! "$PYTHON" -u "$RBO_SCRIPT" \
        --snapshot "$bfm_file" \
        --avpos "$avpos_file" \
        --chain-length "$run_chain_length" \
        --output-dir "$rbo_run_dir"; then
        echo "  ERROR: RBO analysis failed for $bfm_file" >&2
        pipeline_failed=1
    fi

done

echo "══════════════════════════════════════════"
if [ "$pipeline_failed" -ne 0 ]; then
    echo "Completed with errors." >&2
    exit 1
fi
echo "All done."
