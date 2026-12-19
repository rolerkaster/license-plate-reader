#!/usr/bin/env bash
# Run from WSL with zero, one or two local video paths.
set -euo pipefail

root=$(cd -- "$(dirname -- "$0")" && pwd)
if (( $# > 2 )); then
    echo 'Укажите один или два видеофайла. Для тестовых роликов запустите bash demo.sh без аргументов.' >&2
    exit 2
fi
source "$root/scripts/runtime.sh"
python=$(plate_reader_python "$root")

start_file_check() {
    cd -- "$root"
    exec "$python" -m plate_reader demo --device "${PLATE_DEVICE:-auto}" --ocr "${PLATE_OCR:-hybrid}" --rectify
}

if [[ ${1:-} == --files && $# == 1 ]]; then
    start_file_check
fi

videos=()
for file in "$@"; do
    if [[ "$file" =~ ^[A-Za-z]: ]] && command -v wslpath >/dev/null; then
        file=$(wslpath -u "$file")
    fi
    if [[ ! -f "$file" ]]; then
        echo "Видеофайл не найден — $file" >&2
        exit 1
    fi
    videos+=("$(realpath -- "$file")")
done

cd -- "$root"
if (( $# == 0 )); then
    videos=(data/demo/photos-1.mp4 data/demo/photos-2.mp4)
    if [[ ! -e "${videos[0]}" && ! -e "${videos[1]}" ]]; then
        if [[ ! -f data/assessment/2026-12-16/release/blind/after/sample.csv ]]; then
            echo 'Демонстрационные видео не найдены. Загрузите фото или видео в браузере.'
            start_file_check
        fi
        "$python" scripts/make_demo_videos.py
    fi
    echo 'Демонстрационные ролики созданы из размеченных фотографий.'
fi
exec "$python" -m plate_reader demo --device "${PLATE_DEVICE:-auto}" --video "${videos[@]}" --ocr "${PLATE_OCR:-lddl-ru}" --rectify
