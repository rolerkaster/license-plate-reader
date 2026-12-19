#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
source scripts/runtime.sh
python=$(plate_reader_python "$PWD")
if [[ ! -f config.json ]]; then
    echo 'Создайте config.json по образцу config.example.json и укажите камеры ZoneMinder.' >&2
    exit 1
fi
exec "$python" -m plate_reader serve --device "${PLATE_DEVICE:-auto}" --ocr "${PLATE_OCR:-hybrid}" --rectify "$@"
