#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

if [ "$#" -eq 0 ]; then
    if [ -n "${TRAIN_DATA_PATH}" ]; then
        set -- --data_path "${TRAIN_DATA_PATH}"
    elif [ -f "${SCRIPT_DIR}/demo_1000.parquet" ]; then
        set -- --data_path "${SCRIPT_DIR}/demo_1000.parquet"
    else
        echo "Usage: bash analyze.sh --data_path /path/to/data_dir_or_parquet [--schema_path /path/to/schema.json]" >&2
        echo "Or set TRAIN_DATA_PATH to the full data directory." >&2
        exit 2
    fi
fi

python3 -u "${SCRIPT_DIR}/analyze_seq_time_windows.py" \
    "$@"
