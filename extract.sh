#!/usr/bin/env bash
set -euo pipefail

root=${1:-/home/fernando/projects/stick}
if [[ ! -d "$root" ]]; then
    printf 'Directory not found: %s\n' "$root" >&2
    exit 1
fi

scan_file=$(mktemp)
trap 'rm -f -- "$scan_file"' EXIT
declare -A processed=()
status=0
processed_count=0

decompress_gzip() {
    local archive=$1 output

    if ! gzip --test -- "$archive"; then
        printf 'Could not read gzip file: %q\n' "$archive" >&2
        return 1
    fi

    output=${archive%.*}
    if [[ -e "$output" || -L "$output" ]]; then
        printf 'Skipping gzip %q; output already exists: %q\n' \
            "$archive" "$output"
        return 0
    fi

    printf 'Decompressing gzip %q to %q (source is kept)\n' \
        "$archive" "$output"
    if ! gzip --decompress --keep -- "$archive"; then
        printf 'Failed to decompress gzip: %q\n' "$archive" >&2
        return 1
    fi
}

while :; do
    if ! find "$root" -type f \
        \( -iname '*.tar' -o -iname '*.tar.*' -o -iname '*.tgz' \
        -o -iname '*.tbz' -o -iname '*.tbz2' -o -iname '*.txz' \
        -o -iname '*.taz' -o -iname '*.tzst' -o -iname '*.gz' \) \
        -print0 >"$scan_file"; then
        printf 'Failed while searching: %s\n' "$root" >&2
        exit 1
    fi

    found_new=0
    while IFS= read -r -d '' archive; do
        if [[ ${processed["$archive"]-} == 1 ]]; then
            continue
        fi
        processed["$archive"]=1
        found_new=1
        processed_count=$((processed_count + 1))

        if [[ "$archive" == *.[gG][zZ] && \
            "$archive" != *.[tT][aA][r].[gG][zZ] ]]; then
            if ! decompress_gzip "$archive"; then
                status=1
            fi
            continue
        fi

        destination=$(dirname -- "$archive")
        if tar --list --file="$archive" >/dev/null 2>&1; then
            printf 'Extracting tar %q into %q (existing files are kept)\n' \
                "$archive" "$destination"
            if ! tar --extract --file="$archive" --directory="$destination" \
                --no-same-owner --no-same-permissions --skip-old-files; then
                printf 'Failed to extract tar: %q\n' "$archive" >&2
                status=1
            fi
            continue
        fi

        if [[ "$archive" == *.[gG][zZ] ]]; then
            if ! decompress_gzip "$archive"; then
                status=1
            fi
        else
            printf 'Could not read tar archive: %q\n' "$archive" >&2
            status=1
        fi
    done <"$scan_file"

    if (( found_new == 0 )); then
        break
    fi
done

printf 'Finished scanning %s; processed %d archive file(s).\n' \
    "$root" "$processed_count"
exit "$status"
