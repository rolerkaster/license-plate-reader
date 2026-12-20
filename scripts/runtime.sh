#!/usr/bin/env bash
# Shared interpreter selection for the two WSL launchers.
plate_reader_python() {
    local root=$1
    if [[ ${PLATE_DEVICE:-auto} != cpu && -f "$root/.venv-cuda/ready" &&
          -s "$root/.venv-cuda/bin/python" && -x "$root/.venv-cuda/bin/python" ]]; then
        printf '%s\n' "$root/.venv-cuda/bin/python"
    elif [[ -s "$root/.venv/bin/python" && -x "$root/.venv/bin/python" ]]; then
        printf '%s\n' "$root/.venv/bin/python"
    else
        echo 'Создайте окружение .venv по инструкции в README.md.' >&2
        return 1
    fi
}
