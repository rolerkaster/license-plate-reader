#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
python=.venv/bin/python
if [[ ${PLATE_DEVICE:-auto} != cpu && -f .venv-cuda/ready && -s .venv-cuda/bin/python && -x .venv-cuda/bin/python ]]; then
    python=.venv-cuda/bin/python
fi
if [[ ! -s "$python" || ! -x "$python" ]]; then
    echo 'Для установки выполните python3 -m scripts.install.' >&2
    exit 1
fi
if [[ ! -f config.json ]]; then
    echo 'Создайте config.json по образцу config.example.json и укажите камеры ZoneMinder.' >&2
    exit 1
fi
exec "$python" -m plate_reader serve --device "${PLATE_DEVICE:-auto}" --ocr "${PLATE_OCR:-hybrid}" --rectify "$@"
