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
OUTPUT_PREFIX="${OUTPUT_PREFIX:-${ROOT_DIR%/}-pipeline-output}"   # + -FB / -FBFE / -RBO
RBO_OUTPUT_ROOT="${RBO_OUTPUT_ROOT:-${OUTPUT_PREFIX}-RBO}"
EXTRACT_SCRIPT="${EXTRACT_SCRIPT:-$SCRIPT_DIR/finite-ext/0extractPosConn.py}"
RBO_SCRIPT="${RBO_SCRIPT:-$SCRIPT_DIR/exc-vol/rbo.py}"
RUN_EXTRACT_AND_EQUILIBRATE="${RUN_EXTRACT_AND_EQUILIBRATE:-false}"
MODELS="${MODELS:-FBFE FB}"          # space separated; first one receives the extraction
CHAIN_LENGTH="${CHAIN_LENGTH:-}"
PYTHON="${PYTHON:-python3}"

declare -A EQ_SCRIPT
EQ_SCRIPT[FBFE]="${FBFE_SCRIPT:-$SCRIPT_DIR/finite-ext/1equilibration-gpu.py}"
EQ_SCRIPT[FB]="${FB_SCRIPT:-$SCRIPT_DIR/force-balance/1equilibration-gpu.py}"
# ────────────────────────────────────────────────────────────────

read -r -a models <<< "$MODELS"

for required_path in "$ROOT_DIR" "$RBO_SCRIPT"; do
    if [ ! -e "$required_path" ]; then
        echo "ERROR: required path does not exist: $required_path" >&2
        exit 1
    fi
done

case "$RUN_EXTRACT_AND_EQUILIBRATE" in
    true|false) ;;
    *) echo "ERROR: RUN_EXTRACT_AND_EQUILIBRATE must be true or false." >&2; exit 1 ;;
esac

if [ "$RUN_EXTRACT_AND_EQUILIBRATE" = true ]; then
    if [ "${#models[@]}" -eq 0 ]; then
        echo "ERROR: MODELS is empty." >&2
        exit 1
    fi
    [ -e "$EXTRACT_SCRIPT" ] || { echo "ERROR: required path does not exist: $EXTRACT_SCRIPT" >&2; exit 1; }
    EXTRACT_SCRIPT="$(realpath -- "$EXTRACT_SCRIPT")"
    for model in "${models[@]}"; do
        script="${EQ_SCRIPT[$model]-}"
        if [ -z "$script" ]; then
            echo "ERROR: unknown model '$model' or no script set (use FBFE_SCRIPT / FB_SCRIPT)." >&2
            exit 1
        fi
        [ -e "$script" ] || { echo "ERROR: script for $model does not exist: $script" >&2; exit 1; }
        EQ_SCRIPT[$model]="$(realpath -- "$script")"
    done
fi

ROOT_DIR="$(cd -- "$ROOT_DIR" && pwd -P)"
RBO_SCRIPT="$(realpath -- "$RBO_SCRIPT")"

if [ -n "$CHAIN_LENGTH" ] &&
    { ! [[ "$CHAIN_LENGTH" =~ ^[0-9]+$ ]] || [ "$CHAIN_LENGTH" -lt 2 ]; }; then
    echo "ERROR: CHAIN_LENGTH must be an integer of at least 2." >&2
    exit 1
fi

infer_chain_length() {
    local directory="$1" name parent
    while :; do
        name="${directory##*/}"
        if [[ "$name" =~ ^N([0-9]+)$ ]]; then
            printf '%s\n' "${BASH_REMATCH[1]}"
            return 0
        fi
        [ "$directory" = "$ROOT_DIR" ] && break
        parent="$(dirname -- "$directory")"
        [ "$parent" = "$directory" ] && break
        directory="$parent"
    done
    return 1
}

# Symlink every extracted input (not output-gpu) from $1 into $2.
link_inputs() {
    local src="$1" dst="$2" item name
    mkdir -p "$dst" || return 1
    for item in "$src"/*; do
        [ -e "$item" ] || continue
        name="$(basename -- "$item")"
        [ "$name" = "output-gpu" ] && continue
        ln -sfn "$item" "$dst/$name" || return 1
    done
}

# Run one equilibration in $3 with script $2 (model $1); verify its output.
run_equilibration() {
    local model="$1" script="$2" run_dir="$3" chain_length="$4"
    local summary="$run_dir/output-gpu/equilibration_summary.txt"
    rm -rf "$run_dir/output-gpu"      # never reuse results from an earlier run
    echo "  [$model] running $script ..."
    ( cd "$run_dir" && BFM_DATA_DIR="$run_dir" "$PYTHON" -u "$script" ) || return 1
    if [ ! -f "$summary" ]; then
        echo "  ERROR: [$model] no summary written: $summary" >&2
        return 1
    fi
    if ! awk -F' = ' -v n="$chain_length" \
        '$1=="N"{found=1; ok=($2+0==n)} END{exit !(found&&ok)}' "$summary"; then
        echo "  ERROR: [$model] N in $summary does not match chain length $chain_length" >&2
        return 1
    fi
}

mapfile -d '' -t bfm_files < <(find "$ROOT_DIR" -type f -name "LastConfig.bfm" -print0 | sort -z)
if [ "${#bfm_files[@]}" -eq 0 ]; then
    echo "ERROR: no LastConfig.bfm files found under $ROOT_DIR" >&2
    exit 1
fi

mkdir -p "$RBO_OUTPUT_ROOT" || { echo "ERROR: cannot create $RBO_OUTPUT_ROOT" >&2; exit 1; }
RBO_OUTPUT_ROOT="$(cd -- "$RBO_OUTPUT_ROOT" && pwd -P)"

declare -A MODEL_ROOT
if [ "$RUN_EXTRACT_AND_EQUILIBRATE" = true ]; then
    for model in "${models[@]}"; do
        MODEL_ROOT[$model]="${OUTPUT_PREFIX}-${model}"
        mkdir -p "${MODEL_ROOT[$model]}" || { echo "ERROR: cannot create ${MODEL_ROOT[$model]}" >&2; exit 1; }
        MODEL_ROOT[$model]="$(cd -- "${MODEL_ROOT[$model]}" && pwd -P)"
    done
fi

pipeline_failed=0
for bfm_file in "${bfm_files[@]}"; do

    bfm_dir="$(dirname "$bfm_file")"
    relative_dir="${bfm_dir#"$ROOT_DIR"/}"
    [ "$bfm_dir" = "$ROOT_DIR" ] && relative_dir="."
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
    echo "Processing: $bfm_file  (chain length $run_chain_length)"

    if [ "$RUN_EXTRACT_AND_EQUILIBRATE" = true ]; then
        first_model="${models[0]}"
        first_dir="${MODEL_ROOT[$first_model]}/$relative_dir"

        # 1) extract once, into the first model's run folder
        extracted=false
        if ! mkdir -p "$first_dir"; then
            echo "ERROR: cannot create $first_dir, skipping extraction." >&2
            pipeline_failed=1
        else
            echo "  Running $EXTRACT_SCRIPT -> $first_dir"
            if "$PYTHON" -u "$EXTRACT_SCRIPT" "$bfm_file" --output-dir "$first_dir"; then
                extracted=true
            else
                echo "  ERROR: extraction failed for $bfm_file, skipping equilibration." >&2
                pipeline_failed=1
            fi
        fi

        # 2) equilibrate with every model on identical inputs
        if [ "$extracted" = true ]; then
            for model in "${models[@]}"; do
                run_dir="${MODEL_ROOT[$model]}/$relative_dir"
                if [ "$run_dir" != "$first_dir" ]; then
                    if ! link_inputs "$first_dir" "$run_dir"; then
                        echo "  ERROR: [$model] cannot link inputs into $run_dir" >&2
                        pipeline_failed=1
                        continue
                    fi
                fi
                if ! run_equilibration "$model" "${EQ_SCRIPT[$model]}" "$run_dir" "$run_chain_length"; then
                    echo "  ERROR: [$model] equilibration failed for $bfm_file" >&2
                    pipeline_failed=1
                fi
            done
        fi
    fi

    # 3) RBO, once per snapshot
    if [ ! -f "$avpos_file" ]; then
        echo "  ERROR: avpos.dat not found beside $bfm_file: $avpos_file" >&2
        pipeline_failed=1
        continue
    fi
    if ! mkdir -p "$rbo_run_dir"; then
        echo "ERROR: cannot create $rbo_run_dir, skipping RBO." >&2
        pipeline_failed=1
        continue
    fi
    echo "  Running RBO analysis -> $rbo_run_dir"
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