#!/bin/bash
# Tar each task directory under tasks/ into tasks_zipped/<task_name>.tar.gz
SRC="$(cd "$(dirname "$0")" && pwd)/tasks"
DST="$(cd "$(dirname "$0")" && pwd)/tasks_zipped"

mkdir -p "$DST"

for task_dir in "$SRC"/*/; do
    task_name=$(basename "$task_dir")
    tar -czf "$DST/${task_name}.tar.gz" -C "$SRC" "$task_name"
    echo "  packed $task_name"
done

echo "Done: $(ls "$DST"/*.tar.gz | wc -l) tarballs in $DST"
