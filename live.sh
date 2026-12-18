#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ ! -x .venv/bin/python ]]; then
    echo 'Создайте окружение .venv по инструкции в README.md.' >&2
    exit 1
fi
if [[ ! -f config.json ]]; then
    echo 'Создайте config.json по образцу config.example.json и укажите камеры ZoneMinder.' >&2
    exit 1
fi
exec .venv/bin/python -m plate_reader serve --ocr "${PLATE_OCR:-hybrid}" --rectify "$@"
